import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

try:
    from torchvision.models import ResNet18_Weights, ResNet50_Weights
    _NEW_TV_API = True
except Exception:
    _NEW_TV_API = False

class FPN(nn.Module):
    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, 1) for in_ch in in_channels_list])
        self.smooth_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in in_channels_list])
        self.global_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, features):
        laterals = [lat(f) for lat, f in zip(self.lateral_convs, features)]
        pyramid = []
        for i in range(len(laterals) - 1, -1, -1):
            if i == len(laterals) - 1:
                p = laterals[i]
            else:
                p = laterals[i] + F.interpolate(
                    pyramid[0], size=laterals[i].shape[2:], mode='nearest')
            p = self.smooth_convs[i](p)
            pyramid.insert(0, p)
        fused = [self.global_pool(p).flatten(1) for p in pyramid]
        return torch.cat(fused, dim=1)

class CosineClassifier(nn.Module):
    def __init__(self, feat_dim, num_classes, scale_init=16.0):
        super().__init__()
        w = F.normalize(torch.randn(num_classes, feat_dim), dim=1)
        self.weight = nn.Parameter(w)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, x):
        x_n = F.normalize(x, dim=1)
        w_n = F.normalize(self.weight, dim=1)
        return self.scale * (x_n @ w_n.t())

class Backbone(nn.Module):
    def __init__(self, arch='resnet18', img_size=32, pretrained=True):
        super().__init__()
        if arch == 'resnet18':
            if _NEW_TV_API:
                w = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
                rn = models.resnet18(weights=w)
            else:
                rn = models.resnet18(pretrained=pretrained)
            in_chs = [64, 128, 256, 512]
        elif arch == 'resnet50':
            if _NEW_TV_API:
                w = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
                rn = models.resnet50(weights=w)
            else:
                rn = models.resnet50(pretrained=pretrained)
            in_chs = [256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported arch: {arch}")

        if img_size <= 64:
            rn.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1,
                                 padding=1, bias=False)
            rn.maxpool = nn.Identity()

        self.conv1 = rn.conv1; self.bn1 = rn.bn1; self.relu = rn.relu
        self.maxpool = rn.maxpool
        self.layer1 = rn.layer1; self.layer2 = rn.layer2
        self.layer3 = rn.layer3; self.layer4 = rn.layer4
        self.fpn = FPN(in_chs, out_channels=256)
        self.feat_dim = 256 * 4

    def get_features(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        c2 = self.layer1(x); c3 = self.layer2(c2)
        c4 = self.layer3(c3); c5 = self.layer4(c4)
        return self.fpn([c2, c3, c4, c5])

    def forward(self, x):
        return self.get_features(x)

class AdaptiveStarPrototypes(nn.Module):

    def __init__(self, num_classes, feat_dim, max_sat=8):
        super().__init__()
        self.num_classes = int(num_classes)
        self.feat_dim = int(feat_dim)
        self.max_sat = int(max_sat)
        stars = F.normalize(torch.randn(num_classes, feat_dim), dim=1)
        sats = torch.zeros(num_classes, max_sat, feat_dim)
        self.register_buffer('stars', stars)
        self.register_buffer('satellites', sats)
        self.register_buffer('sat_counts',
                             torch.zeros(num_classes, dtype=torch.long))
        self.register_buffer('sat_weights',
                             torch.zeros(num_classes, max_sat,
                                         dtype=torch.float32))
        self.register_buffer('is_seen',
                             torch.zeros(num_classes, dtype=torch.bool))

    @torch.no_grad()
    def add_satellites_merged(self, c, new_sats, budget, decay=0.9,
                              new_w_ratio=0.5, old_keep_ratio=0.25):
        c = int(c)
        dev = self.stars.device
        old_k = int(self.sat_counts[c].item())

        self.sat_weights[c].mul_(float(decay))

        if old_k > 0:
            old_sats = self.satellites[c, :old_k].clone()
            old_w = self.sat_weights[c, :old_k].clone()
        else:
            old_sats = torch.zeros(0, self.feat_dim, device=dev)
            old_w = torch.zeros(0, device=dev)

        new_list = [F.normalize(s.to(dev), dim=0)
                    for s in new_sats[:budget]]
        if new_list:
            new_sats_t = torch.stack(new_list, dim=0)
            if old_w.numel() > 0 and float(old_w.median()) > 0:
                base_w = float(old_w.median()) * float(new_w_ratio)
            else:
                base_w = 0.5
            base_w = max(0.3, min(1.0, base_w))
            new_w = torch.full((new_sats_t.size(0),), base_w, device=dev)
            all_sats = torch.cat([old_sats, new_sats_t], dim=0)
            all_w = torch.cat([old_w, new_w], dim=0)
        else:
            all_sats = old_sats
            all_w = old_w

        if all_sats.size(0) == 0:
            self.sat_weights[c].zero_()
            self.sat_counts[c] = 0
            return

        if all_sats.size(0) > budget:
            n_old = old_sats.size(0)
            n_new = all_sats.size(0) - n_old

            keep_old_min = min(n_old, max(1, int(budget * old_keep_ratio)))
            keep_new_max = budget - keep_old_min

            if n_old > 0:
                old_order = torch.argsort(old_w, descending=True)
                keep_old = min(n_old, budget - min(n_new, keep_new_max))
                keep_old = max(keep_old, keep_old_min)
                keep_old = min(keep_old, n_old)
                old_order = old_order[:keep_old]
            else:
                old_order = torch.zeros(0, dtype=torch.long, device=dev)
                keep_old = 0

            remaining_slots = budget - keep_old
            if n_new > 0 and remaining_slots > 0:
                new_w_local = all_w[n_old:]
                new_order_local = torch.argsort(
                    new_w_local, descending=True)[:remaining_slots]
            else:
                new_order_local = torch.zeros(0, dtype=torch.long, device=dev)

            if old_order.numel() > 0 and new_order_local.numel() > 0:
                all_sats = torch.cat([
                    all_sats[:n_old][old_order],
                    all_sats[n_old:][new_order_local]
                ], dim=0)
                all_w = torch.cat([
                    all_w[:n_old][old_order],
                    all_w[n_old:][new_order_local]
                ], dim=0)
            elif old_order.numel() > 0:
                all_sats = all_sats[:n_old][old_order]
                all_w = all_w[:n_old][old_order]
            elif new_order_local.numel() > 0:
                all_sats = all_sats[n_old:][new_order_local]
                all_w = all_w[n_old:][new_order_local]
            else:
                self.sat_weights[c].zero_()
                self.sat_counts[c] = 0
                return

        if all_w.numel() > 0 and all_w.max() > 0:
            all_w = all_w / all_w.max()

        k = all_sats.size(0)
        self.satellites[c].zero_()
        self.sat_weights[c].zero_()
        for j in range(k):
            self.satellites[c, j] = F.normalize(all_sats[j], dim=0)
            self.sat_weights[c, j] = all_w[j]
        self.sat_counts[c] = k

    @torch.no_grad()
    def normalize(self):
        if self.num_classes == 0:
            return
        self.stars.copy_(F.normalize(self.stars, dim=1))
        if self.sat_counts.numel() == 0 or self.sat_counts.max().item() == 0:
            return
        sats_norm = F.normalize(self.satellites, dim=2)
        mask = (torch.arange(self.max_sat, device=sats_norm.device)
                .view(1, -1, 1) < self.sat_counts.view(-1, 1, 1))
        self.satellites.copy_(torch.where(mask, sats_norm,
                                          torch.zeros_like(sats_norm)))

    def get_all_prototypes(self):
        star_list, cls_list = [], []
        for c in range(self.num_classes):
            if not bool(self.is_seen[c].item()):
                continue
            star_list.append(self.stars[c:c + 1]);
            cls_list.append(c)
        for c in range(self.num_classes):
            if not bool(self.is_seen[c].item()):
                continue
            k = int(self.sat_counts[c].item())
            if k > 0:
                star_list.append(self.satellites[c, :k])
                cls_list.extend([c] * k)
        if not star_list:
            return (torch.empty(0, self.feat_dim, device=self.stars.device),
                    torch.empty(0, dtype=torch.long, device=self.stars.device))
        protos = F.normalize(torch.cat(star_list, dim=0), dim=1)
        cls_t = torch.tensor(cls_list, dtype=torch.long,
                             device=self.stars.device)
        return protos, cls_t

    @torch.no_grad()
    def ema_update_stars(self, class_sum, class_count, seen_set,
                         momentum=0.97, min_count=3):
        valid = torch.zeros(self.num_classes, dtype=torch.bool,
                            device=self.stars.device)
        for c in seen_set:
            if class_count[c].item() >= min_count:
                valid[c] = True
        n_upd = int(valid.sum().item())
        if n_upd == 0:
            return 0
        denom = class_count.clamp(min=1).unsqueeze(1)
        targets = F.normalize(class_sum / denom, dim=1)
        old = F.normalize(self.stars, dim=1)
        blended = F.normalize(momentum * old + (1 - momentum) * targets, dim=1)
        self.stars[valid] = blended[valid]
        return n_upd
