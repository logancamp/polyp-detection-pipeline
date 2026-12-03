# standard libraries
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

# my modules
from baseline.augment import TO_TENSOR


# used for ablation tests
def frozen_encoder(pretrained=True):
    return smp.encoders.get_encoder("resnet34", weights="imagenet" if pretrained else None).eval()


@torch.no_grad()
def polyp_embeddings(encoder, images, polyps, device, batch=16, levels=(3, 4)):
    # average the encoder's feature maps of the polyp mask
    was_training = encoder.training # use to put it back afterwards
    encoder.eval()
    by_img = {}
    for k, p in enumerate(polyps):
        by_img.setdefault(p.img, []).append(k)
    
    # compute the embeddings for each polyp in batches
    rows = [None] * len(polyps)
    img_ids = sorted(by_img)
    for s in range(0, len(img_ids), batch):
        ids = img_ids[s:s + batch]
        x = torch.stack([TO_TENSOR(image=images[i])["image"] for i in ids]).to(device)
        x = x[:, :encoder.conv1.in_channels] # v2: with --depth the frozen 3-channel encoder skips the depth channel
        feats = [encoder(x)[l] for l in levels] # encoders give a list of feature maps
        
        # compute the average feature vector for each polyp in the batch
        for b, i in enumerate(ids):
            for k in by_img[i]:
                m = torch.from_numpy(polyps[k].full_mask(images[i].shape[0])).float()[None, None].to(device)
                vec = []
                
                # average the feature maps inside the polyp mask
                for f in feats:
                    mm = F.interpolate(m, size=f.shape[-2:], mode="area")[0, 0] # mask shrunk to feature size
                    if mm.sum() < 1e-6: # polyp smaller than one cell
                        mm = (mm == mm.max()).float()
                    vec.append((f[b] * mm).sum((1, 2)) / mm.sum()) # weighted average inside the mask
                
                rows[k] = torch.cat(vec).float().cpu().numpy()
    
    encoder.train(was_training)
    return np.stack(rows)


def make_reducer(dim=20):
    # standardize with PCA (distance = cosine similarity)
    return make_pipeline(StandardScaler(), PCA(n_components=dim, random_state=0), Normalizer())


def dbscan_groups(z, min_samples=5, min_size=10, max_noise=0.3):
    # DBSCAN on the polyp embeddings
    dist = NearestNeighbors(n_neighbors=min_samples).fit(z).kneighbors(z)[0][:, -1]
    
    best = None
    for eps in np.quantile(dist, np.linspace(0.05, 0.95, 37)):
        lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(z)
        n_big = int((np.bincount(lab[lab >= 0]) >= min_size).sum()) if (lab >= 0).any() else 0
        noise = (lab < 0).mean()
        score = (noise <= max_noise, n_big, -noise)
        
        if best is None or score > best[0]:
            best = (score, eps, lab)
    
    # return the best clustering results found
    _, eps, lab = best
    sizes = np.bincount(lab[lab >= 0]) if (lab >= 0).any() else np.array([], int)
    big = [c for c in range(len(sizes)) if sizes[c] >= min_size]
    noise_id = len(big)
    labels = np.array([big.index(l) if l in big else noise_id for l in lab])
    return labels, float(eps)


def holdout_split(polyps, labels, n_images, val_frac, seed):
    # hold out a slice of each group as a validation set    
    img_group = np.full(n_images, -1)
    biggest = np.zeros(n_images)
    
    # find biggest
    for p, g in zip(polyps, labels):
        if p.area > biggest[p.img]:
            biggest[p.img], img_group[p.img] = p.area, g
    
    # find best split for trian/val
    has_polyp = np.where(img_group >= 0)[0]
    counts = np.bincount(img_group[has_polyp])
    splittable = has_polyp[counts[img_group[has_polyp]] >= 2]
    _, val = train_test_split(splittable, test_size=val_frac, stratify=img_group[splittable], random_state=seed)
    val = set(val.tolist())
    return [i for i in range(n_images) if i not in val], sorted(val)


# --cluster: other methods like kmeans and HDBSCAN
def kmeans_groups(z, n_clusters=8):
    return KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit_predict(z), float(n_clusters)

# not really used, but here to test
def hdbscan_groups(z, min_size=10):
    lab = HDBSCAN(min_cluster_size=min_size, copy=True).fit_predict(z)
    noise_id = lab.max() + 1
    return np.where(lab < 0, noise_id, lab), float(min_size)
