import os
import yaml


class TextConfig(dict):
    def __init__(self, config_path):
        with open(config_path, 'r') as f:
            self._yaml = f.read()
            self._dict = yaml.load(self._yaml, Loader=yaml.FullLoader)
            self._dict['PATH'] = os.path.dirname(config_path)

    def __getattr__(self, name):
        if self._dict.get(name) is not None:
            return self._dict[name]

        if DEFAULT_CONFIG.get(name) is not None:
            return DEFAULT_CONFIG[name]

        return None

    def print(self):
        print('Model configurations:')
        print('---------------------------------')
        print(self._yaml)
        print('')
        print('---------------------------------')
        print('')


DEFAULT_CONFIG = {
    'MAX_TEXT_LENGTH': 32,
    'TEXT_DIM': 512,
    'TEXT_HEADS': 8,
    'TEXT_LAYERS': 6,
    'TEXT_VOCAB_SIZE': 49408,

    'CAPTION': "./datasets/CUB_200_2011/caption.json",
}