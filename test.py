# python test.py --name mural_diffusion --model tdanet \
from options import test_options
from dataloader import data_loader
from model import create_model
from util import visualizer
import torch
import os
import time


if __name__ == '__main__':
    opt = test_options.TestOptions().parse()

    dataset = data_loader.dataloader(opt)
    dataset_size = len(dataset) * opt.batchSize
    print('testing images = %d' % dataset_size)

    model = create_model(opt)
    model.eval()

    visualizer = visualizer.Visualizer(opt)

    os.makedirs(opt.results_dir, exist_ok=True)
    total_time = 0.0
    for i, data in enumerate(dataset):
        with torch.no_grad():
            t0 = time.time()
            model.set_input(data)
            model.test()
            total_time += time.time() - t0

    print('Average inference time per batch: %.3f s' % (total_time / max(1, len(dataset))))
    truths = []
    for file in os.listdir(opt.results_dir):
        if file.endswith('_truth.png'):
            truths.append(os.path.join(opt.results_dir, file))
    truths.sort()

    out_name = 'eval_' + os.path.basename(opt.results_dir.rstrip('/')) + '.flist'
    with open(out_name, 'w') as f:
        for file in truths:
            f.write(file + '\n')

    print('Saved evaluation flist to %s (%d images)' % (out_name, len(truths)))