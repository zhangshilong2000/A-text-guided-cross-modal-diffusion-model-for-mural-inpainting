from .base_options import BaseOptions


class TrainOptions(BaseOptions):
    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)

        # training schedule
        parser.add_argument('--iter_count', type=int, default=1,
                            help='the starting iteration/epoch count')
        parser.add_argument('--niter', type=int, default=195000,
                            help='# of training iterations with initial learning rate '
                                 '(approx. 150 epochs with batch size 8 on 10,400 images)')
        parser.add_argument('--niter_decay', type=int, default=0,
                            help='# of iterations to decay learning rate to zero')
        parser.add_argument('--continue_train', action='store_true',
                            help='continue training: load the latest model')
        parser.add_argument('--valid_file', type=str,
                            default='/data/dataset/valid', help='valid dataset')

        # learning rate
        parser.add_argument('--lr_policy', type=str, default='cosine',
                            help='learning rate policy [lambda|step|exponent|cosine]')
        parser.add_argument('--lr', type=float, default=1e-4,
                            help='initial learning rate for Adam optimizer')

        # display and checkpointing
        parser.add_argument('--display_freq', type=int, default=100,
                            help='frequency of showing training results on screen')
        parser.add_argument('--print_freq', type=int, default=100,
                            help='frequency of showing training results on console')
        parser.add_argument('--save_latest_freq', type=int, default=1000,
                            help='frequency of saving the latest results at each batch')
        parser.add_argument('--save_iters_freq', type=int, default=10000,
                            help='frequency of saving checkpoints at the end of batch')
        parser.add_argument('--no_html', action='store_true',
                            help='do not save intermediate training results')

        self.isTrain = True

        return parser