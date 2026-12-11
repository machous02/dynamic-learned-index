from pathlib import Path

from download import download_file

ROOT_PATH = Path(__file__).parents[2] / 'data'

BASE_URL = 'https://huggingface.co/datasets/Coda-Research-Group/SISAP_2023_Indexing_Challenge/resolve/main/laion2B-en-clip768v2-n%3D300K.h5'
BASE_PATH = ROOT_PATH / 'laion2B-en-clip768v2-n=300K.h5'


if __name__ == '__main__':
    print('Downloading LAION 300K base vectors (~461 MB)...')
    download_file(BASE_URL, BASE_PATH, 'laion 300K base')
    print('Done.')
