"""Build train_test_data/CREMA-D from a full CREMA-D checkout (AudioWAV + VideoFlash).
Keeps one frame per second of video, as dataset/data/CREMAD/video_preprocessing.py does."""
import csv
import os
import sys

import cv2

src, dst = sys.argv[1], './train_test_data/CREMA-D'
os.makedirs(dst + '/Image-01-FPS', exist_ok=True)
if not os.path.exists(dst + '/AudioWAV'):
    os.symlink(os.path.abspath(src + '/AudioWAV'), dst + '/AudioWAV')

names = []
for split in ('train', 'test'):
    with open('dataset/data/CREMAD/%s.csv' % split, encoding='utf-8-sig') as f:
        names += [row[0] for row in csv.reader(f)]

failed = []
for name in names:
    out = '%s/Image-01-FPS/%s' % (dst, name)
    os.makedirs(out, exist_ok=True)
    video = cv2.VideoCapture('%s/VideoFlash/%s.flv' % (src, name))
    fps = int(video.get(cv2.CAP_PROP_FPS))
    count = 0
    while fps:
        ok, image = video.read()
        if not ok:
            break
        if count % fps == 0:
            cv2.imwrite('%s/%05d.jpg' % (out, count), image)
        count += 1
    if count == 0 or not os.path.exists('%s/AudioWAV/%s.wav' % (dst, name)):
        failed.append(name)

print('%d clips, %d failed %s' % (len(names), len(failed), failed[:10]))
