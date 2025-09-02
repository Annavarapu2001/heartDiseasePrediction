
KAGGLE_USERNAME = "annavarapu2001"
KAGGLE_KEY      = "da92ac56d106a5981d7dd221c181f7b2"

import os, sys, json, subprocess, glob, numpy as np, matplotlib.pyplot as plt
!pip -q install kagglehub tqdm scikit-learn
os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
os.environ["KAGGLE_KEY"]      = KAGGLE_KEY
os.environ.setdefault("KAGGLEHUB_CACHE", "/content/kagglehub-cache")

# ---------------- Data root resolution ----------------
def get_data_root():
    dr = os.environ.get("DATA_ROOT")
    if dr and os.path.isdir(dr):
        print("[info] Using DATA_ROOT:", dr)
        return dr

    kn = "/kaggle/input/ecg-image"
    if os.path.isdir(kn):
        print("[info] Using Kaggle input:", kn)
        return kn

    try:
        import kagglehub
        path = kagglehub.dataset_download("kanishkarathore1604/ecg-image")
        print("[info] KaggleHub path:", path)
        return path
    except Exception as e:
        print("[warn] KaggleHub failed:", repr(e))

    # As a final fallback → Kaggle CLI
    target = "/content/ecg-image"
    if not os.path.isdir(target) or not os.listdir(target):
        print("[info] Downloading with Kaggle CLI to:", target)
        !pip -q install kaggle
        kaggle_dir = os.path.expanduser("~/.kaggle")
        os.makedirs(kaggle_dir, exist_ok=True)
        with open(os.path.join(kaggle_dir, "kaggle.json"), "w") as f:
            json.dump({"username": os.environ["KAGGLE_USERNAME"], "key": os.environ["KAGGLE_KEY"]}, f)
        os.chmod(os.path.join(kaggle_dir, "kaggle.json"), 0o600)
        !kaggle datasets download -d kanishkarathore1604/ecg-image -p "$target" --unzip
    print("[info] Using local:", target)
    return target

# ---------------- Training config ----------------
DATA_ROOT   = get_data_root()
EPOCHS      = 10
BATCH_SIZE  = 64
IMG_SIZE    = 224
IN_CHANNELS = 1        # ECGs are often grayscale → use 1 channel
LR          = 3e-4
WEIGHT_DECAY= 1e-4
NUM_WORKERS = 2
DROPOUT     = 0.20
MAKE_SUBMISSION = True

# ---------------- PyTorch setup ----------------
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Directory finder ----------------
def resolve_split_dirs(root: str):
    """
    Look for train/val directories inside the dataset.
    If 'val' is missing, use 'test' instead.
    Handles wrapper directories like ECG_DATA/.
    """
    def _descend_if_wrapper(r):
        if not os.path.isdir(r): return r
        try:
            kids = [d for d in os.listdir(r) if os.path.isdir(os.path.join(r, d))]
        except Exception:
            return r
        if len(kids) == 1 and os.path.basename(kids[0]).lower() in {"ecg_data","ecgdata","data","dataset"}:
            new_r = os.path.join(r, kids[0])
            print(f"[info] found wrapper dir '{kids[0]}'; using: {new_r}")
            return new_r
        return r

    root = _descend_if_wrapper(root)

    cand_train = ["train","training","Train","Training"]
    cand_val   = ["val","valid","validation","Val","Validation"]
    cand_fb    = ["test","testing","Test","Testing"]

    found_train = found_val = None
    for name in cand_train:
        p = os.path.join(root, name)
        if os.path.isdir(p): found_train = p; break
    for name in cand_val:
        p = os.path.join(root, name)
        if os.path.isdir(p): found_val = p; break
    if found_val is None:
        for name in cand_fb:
            p = os.path.join(root, name)
            if os.path.isdir(p):
                print(f"[warn] No 'val' folder found, using '{name}/' as validation.", file=sys.stderr)
                found_val = p; break

    if not (found_train and found_val):
        kids = sorted(os.listdir(root)) if os.path.isdir(root) else "data_root missing"
        raise FileNotFoundError(f"train/val not found under '{root}'. Saw: {kids}")

    print(f"[info] train: {found_train}\n[info] val:   {found_val}")
    return found_train, found_val

# ---------------- Transforms ----------------
def _to_channels(in_ch):
    if in_ch == 1: return transforms.Grayscale(num_output_channels=1)
    if in_ch == 3: return transforms.Lambda(lambda img: img.convert("RGB"))
    raise ValueError("IN_CHANNELS must be 1 or 3")

def build_transforms(img_size=224, in_ch=1):
    """
    Create augmentation pipeline for train and clean pipeline for val/test.
    """
    mean = [0.5]*in_ch; std = [0.5]*in_ch
    train_tf = transforms.Compose([
        _to_channels(in_ch),
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(7),
        transforms.RandomResizedCrop(img_size, scale=(0.85,1.0), ratio=(0.9,1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        _to_channels(in_ch),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, val_tf

def get_loaders(root, img_size, batch, in_ch, workers):
    train_dir, val_dir = resolve_split_dirs(root)
    train_tf, val_tf = build_transforms(img_size, in_ch)
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds   = datasets.ImageFolder(val_dir,   transform=val_tf)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True,  num_workers=workers, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    return train_ds, val_ds, train_dl, val_dl

# ---------------- Model (ResNet-lite) ----------------
class ConvBNReLU(nn.Module):
    """ Conv2d + BatchNorm + ReLU (common block) """
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)
    def forward(self, x): return self.act(self.bn(self.conv(x)))

class BasicBlock(nn.Module):
    """ ResNet-style residual block """
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch, 3, stride, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.down  = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        iden = x
        out = self.conv1(x)
        out = self.bn2(self.conv2(out))
        if self.down is not None:
            iden = self.down(x)
        out += iden
        return self.act(out)

class DeepECGNet(nn.Module):
    """
    A deeper CNN based on ResNet-like blocks.
    Good balance of capacity + regularization for ECG images.
    """
    def __init__(self, num_classes=4, in_channels=1, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1)
        )
        self.layer1 = self._make_layer(64, 64, 2, 1)
        self.layer2 = self._make_layer(64,128, 2, 2)
        self.layer3 = self._make_layer(128,256, 2, 2)
        self.layer4 = self._make_layer(256,512, 2, 2)
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(512, num_classes)
        # weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)
    def _make_layer(self, in_ch, out_ch, blocks, stride):
        layers = [BasicBlock(in_ch, out_ch, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_ch, out_ch, 1))
        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        x = self.pool(x); x = torch.flatten(x, 1); x = self.drop(x)
        return self.fc(x)

# ---------------- Train/Eval loops ----------------
def train_one_epoch(model, loader, device, opt, crit, scaler):
    model.train(); total=correct=0; running=0.0
    for x,y in tqdm(loader, desc="train"):
        x,y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            out = model(x); loss = crit(out,y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        running += loss.item()*x.size(0)
        pred = out.argmax(1); total += y.size(0); correct += (pred==y).sum().item()
    return running/total, correct/total

@torch.no_grad()
def evaluate(model, loader, device, class_names):
    model.eval(); total=correct=0; y_true=[]; y_pred=[]
    for x,y in tqdm(loader, desc="val"):
        x,y = x.to(device), y.to(device)
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            out = model(x)
        p = out.argmax(1)
        total += y.size(0); correct += (p==y).sum().item()
        y_true += y.cpu().tolist(); y_pred += p.cpu().tolist()
    acc = correct/total
    print(f"\nVal Acc: {acc:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    # plot confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,6)); plt.imshow(cm, interpolation="nearest"); plt.title("Confusion Matrix"); plt.colorbar()
    ticks = np.arange(len(class_names)); plt.xticks(ticks, class_names, rotation=45, ha="right"); plt.yticks(ticks, class_names)
    thr = cm.max()/2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i,j], "d"), ha="center", va="center",
                     color="white" if cm[i,j] > thr else "black")
    plt.ylabel("True"); plt.xlabel("Pred"); plt.tight_layout(); plt.show()
    return acc

# ---------------- Run training ----------------
train_ds, val_ds, train_dl, val_dl = get_loaders(DATA_ROOT, IMG_SIZE, BATCH_SIZE, IN_CHANNELS, NUM_WORKERS)
classes = train_ds.classes; num_classes = len(classes); print("Classes:", classes)

model = DeepECGNet(num_classes=num_classes, in_channels=IN_CHANNELS, dropout=DROPOUT).to(device)
opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
crit = nn.CrossEntropyLoss()
scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

best = 0.0
for ep in range(1, EPOCHS+1):
    tr_loss, tr_acc = train_one_epoch(model, train_dl, device, opt, crit, scaler)
    print(f"[Epoch {ep}] loss={tr_loss:.4f} train_acc={tr_acc:.4f}")
    acc = evaluate(model, val_dl, device, classes)
    best = max(best, acc)
print("Best Val Acc (Deep):", round(best,4))

# Save best weights for reuse
os.makedirs("/content", exist_ok=True)
torch.save({"model": model.state_dict(), "classes": classes}, "/content/deep_best.pt")
print("Saved: /content/deep_best.pt")

# ---------------- Make submission (optional) ----------------
if MAKE_SUBMISSION:
    test_dir = None
    for cand in ["test","testing","Test","Testing"]:
        p = os.path.join(DATA_ROOT, cand)
        if os.path.isdir(p):
            test_dir = p; break
    if test_dir is None:
        print("[info] No test/ or testing/ dir; skipping submission.csv.")
    else:
        _, val_tf = build_transforms(IMG_SIZE, IN_CHANNELS)
        paths = sorted([q for ext in ("*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff")
                        for q in glob.glob(os.path.join(test_dir, ext))])
        import csv
        out_csv = "/content/submission.csv"
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["filename","predicted_label","confidence"])
            model.eval()
            with torch.no_grad():
                for pth in tqdm(paths, desc="predict"):
                    img = Image.open(pth)
                    img = val_tf(img).unsqueeze(0).to(device)
                    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                        logits = model(img); probs = torch.softmax(logits, dim=1)[0]
                    conf, idx = probs.max(dim=0)
                    w.writerow([os.path.basename(pth), classes[idx.item()], f"{conf.item():.6f}"])
        print("Wrote:", out_csv)

