from .base_options import BaseOptions


class TestOptions(BaseOptions):
    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)

        parser.add_argument('--results_dir', type=str, default='./results/',
                            help='saves results here')
        parser.add_argument('--phase', type=str, default='test',
                            help='train, val, test')
        parser.add_argument('--ddim_steps', type=int, default=50,
                            help='number of DDIM sampling steps for inference')
        parser.add_argument('--nsampling', type=int, default=1,
                            help='number of sampling runs per image')
        parser.add_argument('--ncaptions', type=int, default=1,
                            help='number of captions per image used for evaluation')
        parser.add_argument('--save_number', type=int, default=1,
                            help='number of outputs to save per image')

        self.isTrain = False

        return parser