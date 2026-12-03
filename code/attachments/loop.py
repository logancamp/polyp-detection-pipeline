# standard libraries
import lightning as L
import numpy as np
from sklearn.neighbors import NearestNeighbors

# my modules
from attachments.discovery import make_reducer
from attachments.hand_features import describe_polyps # v2 --embed
from attachments.targeting import mix_random, pick_weights, reshow_image_weights, select_weak # v2 targeting knobs
from attachments.stress import make_stress # --stress
from attachments.targeting import focus_mask # --focus
from baseline.model import predict


# Score Polyp
def polyp_dice(prob, polyp, margin=0.25):
    # Dice between the prediction and ONE polyp, so a big neighboring polyp can't hide a missed small one.
    S = prob.shape[0]
    mx, my = int(polyp.w * margin), int(polyp.h * margin)
    x0, y0 = max(0, polyp.x - mx), max(0, polyp.y - my)
    x1, y1 = min(S, polyp.x + polyp.w + mx), min(S, polyp.y + polyp.h + my)
    gt = polyp.full_mask(S)[y0:y1, x0:x1].astype(bool)
    pred = prob[y0:y1, x0:x1] > 0.5
    return 2 * (gt & pred).sum() / (gt.sum() + pred.sum() + 1e-8)


# Pick Training Polyps for Pasting
def nn_weights(z_train, z_missed, missed_dice, k=5):
    # mine aka "ours": for each missed held-out polyp, find k similar polyps to paste more often
    # worse misses (lower Dice) raise it more
    # returns (weights, matches for the log)
    if len(z_missed) == 0:
        return np.ones(len(z_train)), []
    
    w = np.zeros(len(z_train))
    nn = NearestNeighbors(n_neighbors=min(k, len(z_train)), metric="cosine").fit(z_train)
    
    _, idx = nn.kneighbors(z_missed)
    for row, d in zip(idx, missed_dice):
        w[row] += 1.0 - d
        
    return w, idx.tolist()


def hardest_weights(train_dice, frac=0.2):
    # pick Hardest Training Polyps for Pasting with DASA-style weights
    # paste the training polyps the model segments worst
    # no held-out set, no similarity search
    d = np.asarray(train_dice)
    return (d <= np.quantile(d, frac)) * (1.0 - d + 1e-3)


def smallest_weights(areas, frac=1 / 3):
    # pick smallest training polyps for pasting as baseline simple rule
    # hand-picked rule: always paste the smallest third of polyps
    a = np.asarray(areas)
    return (a <= np.quantile(a, frac)).astype(float)


# Between epochs, re-score the held-out polyps and re-picks training polyps
class MissDrivenLoop(L.Callback):
    def __init__(self, a, images, polyps, groups, train_imgs, val_imgs, paster, train_set, frozen):
        self.a, self.images, self.polyps, self.groups = a, images, polyps, groups
        self.train_imgs, self.val_imgs = train_imgs, val_imgs
        self.paster, self.train_set, self.frozen = paster, train_set, frozen
        
        # held-out vs training polyps
        held_out, training = set(val_imgs), set(train_imgs)
        self.val_rows = np.array([k for k, p in enumerate(polyps) if p.img in held_out])
        self.bank_rows = np.array([k for k, p in enumerate(polyps) if p.img in training]) # = paster.polyps order
        self.history = []
        
        # style-stressed misses, hopeless-polyp skipping, size/contrast focus, smoothed weights
        self.val_set = held_out
        self.stress = make_stress(a.stress, [images[i] for i in train_imgs])
        self.zero_rounds = np.zeros(len(self.val_rows), int) # rounds in a row each held-out polyp sat at Dice ~0
        self.focus = focus_mask(a.focus, images, [polyps[k] for k in self.val_rows])
        self.prev_w = None

    def on_train_epoch_end(self, trainer, module):
        done = trainer.current_epoch + 1
        if done < self.a.warmup or (done - self.a.warmup) % self.a.every or done == trainer.max_epochs:
            return  # not a loop epoch
        
        # novel augmentation loop:
        a, unet, n_groups = self.a, module.unet, self.groups.max() + 1

        # forward pass on the held-out images, score every held-out polyp
        # with --stress the held-out images first get a random new-hospital look (attachments/stress.py)
        images = self.images if self.stress is None else [self.stress(im) if i in self.val_set else im for i, im in enumerate(self.images)]
        probs = predict(unet, images, self.val_imgs)
        dice = np.array([polyp_dice(probs[self.polyps[k].img], self.polyps[k]) for k in self.val_rows])
        missed = dice < a.miss_thr
        weak = select_weak(dice, a.miss_mode, a.miss_thr, a.worst_frac) # v2: = missed with the default --miss_mode threshold
        
        # --skip_hopeless: drop polyps stuck at Dice ~0 for that many rounds in a row; --focus: only small / low-contrast ones
        self.zero_rounds = np.where(dice < 0.05, self.zero_rounds + 1, 0)
        if a.skip_hopeless > 0:
            weak &= self.zero_rounds < a.skip_hopeless
        if self.focus is not None:
            weak &= self.focus
        
        rec = {"epoch": done, 
               "heldout_dice": float(dice.mean()), 
               "misses": int(missed.sum()), 
               "n": len(dice),
               "misses_per_group": np.bincount(self.groups[self.val_rows[missed]], minlength=n_groups).tolist(),
               "weak": int(weak.sum()), # how many held-out polyps the loop targeted this round
               "weak_per_group": np.bincount(self.groups[self.val_rows[weak]], minlength=n_groups).tolist()} # v2

        # pick training polyps via dice
        if a.method == "hard": # re-weight by Dice (worse = higher weight)
            train_probs = predict(unet, self.images, self.train_imgs)
            w = hardest_weights(
                [polyp_dice(train_probs[self.polyps[k].img], self.polyps[k]) for k in self.bank_rows])
            
        else:  
            # pick with ours + choose encoder type: 
            # encode, then nearest neighbors / return polyps to paste
            encoder = unet.encoder if a.search_encoder == "updating" else self.frozen # frozen vs updating encoder
            feats = describe_polyps(a.embed, encoder, self.images, self.polyps, module.device) # = polyp_embeddings by default
            z = make_reducer(min(a.pca_dim, feats.shape[1])).fit(feats[self.bank_rows]).transform(feats)
            
            if a.pick_mode == "nn":
                w, rec["matches"] = nn_weights(z[self.bank_rows], z[self.val_rows[weak]], dice[weak], a.knn)
            
            else: # pick modes (attachments/targeting.py)
                w, rec["matches"] = pick_weights(
                    a.pick_mode, 
                    z[self.bank_rows], 
                    z[self.val_rows[weak]], 
                    dice[weak],
                    self.groups[self.bank_rows], 
                    self.groups[self.val_rows[weak]], 
                    a.knn)

        w = mix_random(w, a.random_mix) # v2: share of random picks (0 = unchanged)
        
        # --weight_ema: blend with the last round's weights so one noisy round can't swing the picks
        if a.weight_ema > 0:
            w = np.asarray(w, float) / max(np.sum(w), 1e-8)
            w = w if self.prev_w is None else a.weight_ema * self.prev_w + (1 - a.weight_ema) * w
            self.prev_w = w

        # hand over the new weights for the next epoch's copy-paste
        if a.method == "reweight": 
            # weight each training image by its chosen polyps, no pasting here
            per_img = np.zeros(len(self.images))
            np.add.at(per_img, [self.polyps[k].img for k in self.bank_rows], w)
            img_w = per_img[self.train_imgs]
            self.train_set.extra_weights[:] = img_w if img_w.sum() > 0 else 1.0
        
        else:
            self.paster.set_weights(w)
            if a.reshow_frac > 0: # hybrid: re-shown extra samples follow the same picks
                self.train_set.extra_weights[:] = reshow_image_weights(w, self.polyps, self.bank_rows, self.train_imgs, len(self.images))


        # log the picks and misses
        share = np.bincount(self.groups[self.bank_rows], weights=w / max(w.sum(), 1e-8), minlength=n_groups)
        rec["pick_share_per_group"] = share.round(3).tolist()
        self.history.append(rec)
        print(f"[loop after epoch {done}] held-out polyp Dice {rec['heldout_dice']:.3f} | "
              f"misses {rec['misses']}/{rec['n']}, per group {rec['misses_per_group']} | "
              f"picks per group {rec['pick_share_per_group']}", flush=True)
