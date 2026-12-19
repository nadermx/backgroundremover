import errno
import os
import sys
import zipfile
import numpy as np
import torch
from hsh.library.hash import Hasher
from PIL import Image
from torchvision import transforms

from . import data_loader, u2net
from .. import github


# SHA-256 of the models from github.download_files_from_github, which use the legacy
# format that PyTorch 2.16+ refuses to load with weights_only=True
LEGACY_MODEL_SHA256 = [
    "e7567cde013fb64813973ce6e1ecc25a80c05c3ca7adbc5a54f3c3d90991b854",  # u2netp
    "10025a17f49cd3208afc342b589890e402ee63123d6f2d289a4a0903695cce58",  # u2net
    "13f0396e3f6fbc1d7ab55a8558640bef306a59b9110a5c595eb949ff69cf2414",  # u2net_human_seg
]


def load_state_dict(path, map_location=None):
    if not zipfile.is_zipfile(path) and Hasher().sha256(path) in LEGACY_MODEL_SHA256:
        # Re-save the known model in the zipfile format so it loads with weights_only=True
        torch.save(torch.load(path, map_location="cpu", weights_only=False), path)
    return torch.load(path, map_location=map_location, weights_only=True)


def load_model(model_name: str = "u2net"):
    hasher = Hasher()

    model = {
        'u2netp': (u2net.U2NETP,
                   'e4f636406ca4e2af789941e7f139ee2e',
                   '1rbSTGKAE-MTxBYHd-51l2hMOQPT_7EPy',
                   'U2NET_PATH'),
        'u2net': (u2net.U2NET,
                  '09fb4e49b7f785c9f855baf94916840a',
                  '1ao1ovG1Qtx4b7EoskHXmi2E9rp5CHLcZ',
                  'U2NET_PATH'),
        'u2net_human_seg': (u2net.U2NET,
                            '347c3d51b01528e5c6c071e3cff1cb55',
                            '1-Yg0cxgrNhHP-016FPdp902BR-kSsA4P',
                            'U2NET_PATH')
    }[model_name]

    if model_name == "u2netp":
        net = u2net.U2NETP(3, 1)
        path = os.environ.get(
            "U2NETP_PATH",
            os.path.expanduser(os.path.join("~", ".u2net", model_name + ".pth")),
        )
        if (
            not os.path.exists(path)
            #or hasher.md5(path) != "e4f636406ca4e2af789941e7f139ee2e"
        ):
            github.download_files_from_github(
                path, model_name
            )

    elif model_name == "u2net":
        net = u2net.U2NET(3, 1)
        path = os.environ.get(
            "U2NET_PATH",
            os.path.expanduser(os.path.join("~", ".u2net", model_name + ".pth")),
        )
        if (
            not os.path.exists(path)
            #or hasher.md5(path) != "09fb4e49b7f785c9f855baf94916840a"
        ):
            github.download_files_from_github(
                path, model_name
            )

    elif model_name == "u2net_human_seg":
        net = u2net.U2NET(3, 1)
        path = os.environ.get(
            "U2NET_PATH",
            os.path.expanduser(os.path.join("~", ".u2net", model_name + ".pth")),
        )
        if (
            not os.path.exists(path)
            #or hasher.md5(path) != "347c3d51b01528e5c6c071e3cff1cb55"
        ):
            github.download_files_from_github(
                path, model_name
            )

    else:
        print("Choose between u2net, u2net_human_seg or u2netp", file=sys.stderr)

    try:
        if torch.cuda.is_available():
            net.load_state_dict(load_state_dict(path))
            net.to(torch.device("cuda"))
        else:
            net.load_state_dict(
                load_state_dict(
                    path,
                    map_location="cpu",
                )
            )
    except FileNotFoundError:
        raise FileNotFoundError(
            errno.ENOENT, os.strerror(errno.ENOENT), model_name + ".pth"
        )
    except EOFError:
        print(f"\n{'='*60}")
        print(f"ERROR: Model file appears to be corrupted or incomplete!")
        print(f"Path: {path}")
        print(f"\nThis usually happens when the model download was interrupted.")
        print(f"To fix this:")
        print(f"  1. Delete the corrupted file: rm {path}")
        print(f"  2. Run backgroundremover again to re-download the model")
        print(f"{'='*60}\n")
        raise RuntimeError(f"Corrupted model file at {path}. Please delete it and re-run to download again.")
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"ERROR: Failed to load model '{model_name}'")
        print(f"Path: {path}")
        print(f"Error: {e}")
        print(f"\nIf the error persists:")
        print(f"  1. Try deleting the model file: rm {path}")
        print(f"  2. Run backgroundremover again to re-download")
        print(f"  3. Check if you have enough disk space")
        print(f"{'='*60}\n")
        raise

    net.eval()

    return net


def norm_pred(d):
    ma = torch.max(d)
    mi = torch.min(d)
    dn = (d - mi) / (ma - mi)

    return dn


def preprocess(image):
    label_3 = np.zeros(image.shape)
    label = np.zeros(label_3.shape[0:2])

    if 3 == len(label_3.shape):
        label = label_3[:, :, 0]
    elif 2 == len(label_3.shape):
        label = label_3

    if 3 == len(image.shape) and 2 == len(label.shape):
        label = label[:, :, np.newaxis]
    elif 2 == len(image.shape) and 2 == len(label.shape):
        image = image[:, :, np.newaxis]
        label = label[:, :, np.newaxis]

    transform = transforms.Compose(
        [data_loader.RescaleT(320), data_loader.ToTensorLab(flag=0)]
    )
    sample = transform({"imidx": np.array([0]), "image": image, "label": label})

    return sample


def predict(net, item):
    sample = preprocess(item)

    with torch.no_grad():

        if torch.cuda.is_available():
            inputs_test = torch.cuda.FloatTensor(
                sample["image"].unsqueeze(0).cuda().float()
            )
        else:
            inputs_test = torch.FloatTensor(sample["image"].unsqueeze(0).float())

        d1, d2, d3, d4, d5, d6, d7 = net(inputs_test)

        pred = d1[:, 0, :, :]
        predict = norm_pred(pred)

        predict = predict.squeeze()
        predict_np = predict.cpu().detach().numpy()
        img = Image.fromarray(predict_np * 255).convert("RGB")

        del d1, d2, d3, d4, d5, d6, d7, pred, predict, predict_np, inputs_test, sample
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        return img
