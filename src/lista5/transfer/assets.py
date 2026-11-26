"""Prepare CIFAR-10 and cache pinned TorchVision checkpoints."""

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
from http.client import HTTPException
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity
from torchvision.models import MobileNet_V3_Small_Weights, ResNet18_Weights


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / 'data/CIFAR10'
WEIGHTS_DIR = ROOT / 'downloads/lista5_2'


@dataclass(frozen=True)
class WeightAsset:
    url: str
    size: int
    sha256_prefix: str

    @property
    def filename(self):
        return self.url.rsplit('/', 1)[-1]


WEIGHTS = {
    'resnet18': WeightAsset(ResNet18_Weights.IMAGENET1K_V1.url, 46_830_571, 'f37072fd'),
    'mobilenet_v3_small': WeightAsset(
        MobileNet_V3_Small_Weights.IMAGENET1K_V1.url, 10_306_551, '047dcff4'),
}


def dataset_ready(root):
    folder = root / CIFAR10.base_folder
    files = [*CIFAR10.train_list, *CIFAR10.test_list,
             (CIFAR10.meta['filename'], CIFAR10.meta['md5'])]
    return all(check_integrity(folder / name, checksum) for name, checksum in files)


def prepare_dataset(root, archive=None):
    if dataset_ready(root):
        return
    archive = Path(archive) if archive is not None else root / CIFAR10.filename
    if not check_integrity(archive, CIFAR10.tgz_md5):
        raise ValueError(
            f'Brak poprawnego CIFAR-10 w {root}. Podaj oryginalne archiwum '
            f'{CIFAR10.filename} przez --cifar-archive. Źródło: {CIFAR10.url}')

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as staging:
        staging = Path(staging)
        with tarfile.open(archive, 'r:gz') as source:
            source.extractall(staging, filter='data')
        if not dataset_ready(staging):
            raise ValueError(f'Niekompletny CIFAR-10 po rozpakowaniu {archive}')

        target = root / CIFAR10.base_folder
        target.mkdir(exist_ok=True)
        for item in (staging / CIFAR10.base_folder).iterdir():
            item.replace(target / item.name)


def valid_weight(path, asset):
    if not path.is_file() or path.stat().st_size != asset.size:
        return False
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest().startswith(asset.sha256_prefix)


def local_weight(model, root):
    asset = WEIGHTS[model]
    path = root / asset.filename
    if not valid_weight(path, asset):
        raise ValueError(f'Brak poprawnych wag w {path}. Uruchom '
                         f'uv run lista5 transfer_prepare --weights-dir="{root}".')
    return path


def transfer_once(asset, partial):
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    deadline = monotonic() + 120
    with urlopen(Request(asset.url, headers=headers), timeout=15) as response:
        if response.status == 200:
            offset = 0
        elif (response.status != 206 or not offset or response.headers.get('Content-Range')
              != f'bytes {offset}-{asset.size - 1}/{asset.size}'):
            raise ValueError(f'Nieprawidłowa odpowiedź zakresowa dla {asset.filename}')

        with partial.open('ab' if offset else 'wb') as destination:
            while chunk := response.read1(1024 * 1024):
                offset += len(chunk)
                if offset > asset.size:
                    raise ValueError(f'Odpowiedź przekracza rozmiar {asset.filename}')
                destination.write(chunk)
                if monotonic() >= deadline:
                    raise TimeoutError(f'Przekroczono czas pobierania {asset.filename}')
        if offset != asset.size:
            raise OSError(f'Otrzymano {offset} z {asset.size} bajtów')


def retry_delay(header, fallback):
    if not header:
        return fallback
    try:
        return max(fallback, int(header))
    except ValueError:
        try:
            return max(fallback, (parsedate_to_datetime(header)
                                  - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return fallback


def download(asset, partial):
    for attempt in range(3):
        delay = 2 ** attempt
        try:
            transfer_once(asset, partial)
            return
        except HTTPError as exc:
            exc.close()
            failure = exc
            if exc.code not in (408, 429, 500, 502, 503, 504):
                break
            delay = retry_delay(exc.headers.get('Retry-After'), delay)
        except (OSError, HTTPException) as exc:
            failure = exc
        if attempt == 2 or delay > 30:
            break
        print(f'{asset.filename}: {failure}. Ponowienie za {delay:.0f} s.', flush=True)
        sleep(delay)
        if partial.exists() and partial.stat().st_size == asset.size:
            return
    raise OSError(
        f'Pobieranie {asset.filename} z {asset.url} przerwane: {failure}. '
        'Ponów przygotowanie później lub użyj --import-weights-dir.') from failure


def prepare_weight(asset, root, import_dir=None):
    root.mkdir(parents=True, exist_ok=True)
    path = root / asset.filename
    partial = path.with_suffix('.pth.part')
    with path.with_suffix('.pth.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if valid_weight(path, asset):
            return path
        if import_dir is not None:
            source = import_dir / asset.filename
            if not valid_weight(source, asset):
                raise ValueError(f'Brak poprawnych wag do importu w {source}')
            if source.resolve() != partial.resolve():
                shutil.copyfile(source, partial)
        elif not valid_weight(partial, asset):
            if partial.exists() and partial.stat().st_size >= asset.size:
                partial.unlink()
            print(f'Pobieranie {asset.filename} ({asset.size:,} B)', flush=True)
            download(asset, partial)
        if not valid_weight(partial, asset):
            partial.unlink(missing_ok=True)
            raise ValueError(f'Nieprawidłowy rozmiar lub suma SHA-256 wag {asset.filename}')
        partial.replace(path)
        return path


def prepare_assets(data_dir=None, weights_dir=None, cifar_archive=None, import_weights_dir=None):
    prepare_dataset(Path(data_dir or DATA_DIR), cifar_archive)
    root = Path(weights_dir or WEIGHTS_DIR)
    source = Path(import_weights_dir) if import_weights_dir is not None else None
    return {model: prepare_weight(asset, root, source) for model, asset in WEIGHTS.items()}
