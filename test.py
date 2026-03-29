import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
import sys
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models import MNISTNet, CIFAR10Net, train_mnist, train_cifar10
from attacks import fgsm_targeted, fgsm_untargeted, pgd_targeted, pgd_untargeted


# 콘솔 출력을 파일에도 동시에 저장하는 클래스
class Logger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


# 시드 고정 (재현성 보장)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 결과 저장 폴더 생성
os.makedirs("results", exist_ok=True)

# 실행 결과를 results/output.txt에 저장
sys.stdout = Logger("results/output.txt")


# ============================================================
# 1. 모델 학습
# ============================================================
print("=" * 60)
print("Step 1: Training Models")
print("=" * 60)

# MNIST 학습
mnist_model = train_mnist(epochs=5, batch_size=64, lr=0.001, save_path="mnist_model.pth")
mnist_model.eval()

# CIFAR-10 학습
cifar_model = train_cifar10(epochs=30, batch_size=128, lr=0.001, save_path="cifar10_model.pth")
cifar_model.eval()


# ============================================================
# 2. 테스트 데이터 준비
# ============================================================
print("\n" + "=" * 60)
print("Step 2: Loading Test Data")
print("=" * 60)

mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=transforms.ToTensor())
cifar_test = datasets.CIFAR10(root="./data", train=False, download=True, transform=transforms.ToTensor())

cifar_classes = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]

# 공격 테스트용 샘플 준비 (최소 100개)
NUM_SAMPLES = 1000

mnist_loader = DataLoader(mnist_test, batch_size=NUM_SAMPLES, shuffle=True)
mnist_images, mnist_labels = next(iter(mnist_loader))
mnist_images, mnist_labels = mnist_images.to(device), mnist_labels.to(device)
mnist_targets = (mnist_labels + 1) % 10  # targeted 공격용 타겟 (라벨+1)

cifar_loader = DataLoader(cifar_test, batch_size=NUM_SAMPLES, shuffle=True)
cifar_images, cifar_labels = next(iter(cifar_loader))
cifar_images, cifar_labels = cifar_images.to(device), cifar_labels.to(device)
cifar_targets = (cifar_labels + 1) % 10

print(f"MNIST test samples: {NUM_SAMPLES}")
print(f"CIFAR-10 test samples: {NUM_SAMPLES}")


# ============================================================
# 3. 공격 성공률 측정 함수
# ============================================================
def evaluate_attack(model, images, labels, adv_images, attack_type="untargeted", targets=None):
    """공격 성공률을 계산한다.
    untargeted: 정답이 아닌 다른 클래스로 예측하면 성공
    targeted: 타겟 클래스로 예측하면 성공
    """
    model.eval()
    with torch.no_grad():
        adv_preds = model(adv_images).argmax(dim=1)

    if attack_type == "untargeted":
        success = (adv_preds != labels).sum().item()
    else:  # targeted
        success = (adv_preds == targets).sum().item()

    total = labels.size(0)
    rate = 100.0 * success / total
    return rate, success, total


# ============================================================
# 4. 시각화 함수
# ============================================================
def save_visualization(model, images, adv_images, labels, preds, model_name, attack_name,
                       is_cifar=False, targets=None, eps=None, save_path="results"):
    """원본/적대적/perturbation 이미지를 나란히 시각화하여 저장한다.
    - 원본 이미지에는 모델의 predicted label 표시
    - 적대적 이미지에는 모델의 (잘못된) prediction 표시
    - perturbation은 차이를 증폭하여 시각화
    """
    num_show = 5
    cifar_classes = ["airplane", "automobile", "bird", "cat", "deer",
                     "dog", "frog", "horse", "ship", "truck"]

    # 원본 이미지에 대한 모델 예측
    model.eval()
    with torch.no_grad():
        orig_preds = model(images[:num_show]).argmax(dim=1)

    fig, axes = plt.subplots(num_show, 3, figsize=(12, 16))

    title = f"{model_name} - {attack_name}"
    if eps is not None:
        title += f" (eps={eps})"
    fig.suptitle(title, fontsize=16, fontweight="bold")
    axes[0, 0].set_title("Original Image", fontsize=12)
    axes[0, 1].set_title("Adversarial Image", fontsize=12)
    if is_cifar:
        axes[0, 2].set_title("Perturbation (magnified)\nscaled by: p * 0.5/eps + 0.5\ngray=no change, color=per-channel diff",
                             fontsize=9)
    else:
        axes[0, 2].set_title("Perturbation (magnified)\nscaled by: p * 0.5/eps + 0.5\ngray=no change, white=+, black=-",
                             fontsize=9)

    for i in range(num_show):
        orig = images[i].cpu()
        adv = adv_images[i].cpu()
        perturb = (adv - orig)

        # 라벨 텍스트 준비
        true_label = labels[i].item()
        orig_pred = orig_preds[i].item()
        adv_pred = preds[i].item()

        if is_cifar:
            true_name = cifar_classes[true_label]
            orig_name = cifar_classes[orig_pred]
            adv_name = cifar_classes[adv_pred]
        else:
            true_name = str(true_label)
            orig_name = str(orig_pred)
            adv_name = str(adv_pred)

        if is_cifar:
            axes[i, 0].imshow(orig.permute(1, 2, 0).numpy())
            axes[i, 1].imshow(adv.permute(1, 2, 0).numpy())
            # perturbation: * 0.5 + 0.5로 정규화 (회색=변화없음, 밝음=양수, 어두움=음수)
            perturb_vis = (perturb.permute(1, 2, 0).numpy() * 0.5 / (eps + 1e-8)) + 0.5
            axes[i, 2].imshow(perturb_vis.clip(0, 1))
        else:
            axes[i, 0].imshow(orig.squeeze(), cmap="gray", vmin=0, vmax=1)
            axes[i, 1].imshow(adv.squeeze(), cmap="gray", vmin=0, vmax=1)
            # perturbation: * 0.5 + 0.5로 정규화 (회색=변화없음)
            perturb_vis = (perturb.squeeze().numpy() * 0.5 / (eps + 1e-8)) + 0.5
            axes[i, 2].imshow(perturb_vis.clip(0, 1), cmap="gray")

        # 원본: true label + predicted label
        if targets is not None:
            target_label = targets[i].item()
            if is_cifar:
                target_name = cifar_classes[target_label]
            else:
                target_name = str(target_label)
            axes[i, 0].set_xlabel(f"True: {true_name}  |  Pred: {orig_name}\nTarget: {target_name}", fontsize=9)
        else:
            axes[i, 0].set_xlabel(f"True: {true_name}  |  Pred: {orig_name}", fontsize=9)

        # 적대적: 모델의 (잘못된) prediction
        axes[i, 1].set_xlabel(f"Pred: {adv_name}", fontsize=10, fontweight="bold",
                              color="red" if adv_pred != true_label else "green")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    filename = f"{save_path}/{model_name}_{attack_name}_eps{eps}.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


# ============================================================
# 5. 공격 실행 및 결과 출력
# ============================================================
eps_values = [0.05, 0.1, 0.2, 0.3]
pgd_k = 40
pgd_step = 0.01

# 결과 저장용 딕셔너리
all_results = {}

# --- MNIST 공격 ---
print("\n" + "=" * 60)
print("Step 3: Running Attacks on MNIST")
print("=" * 60)

for eps in eps_values:
    print(f"\n--- MNIST eps={eps} ---")

    # Untargeted FGSM
    adv = fgsm_untargeted(mnist_model, mnist_images, mnist_labels, eps)
    rate, s, t = evaluate_attack(mnist_model, mnist_images, mnist_labels, adv, "untargeted")
    print(f"  FGSM Untargeted: {rate:.1f}% ({s}/{t})")
    all_results[f"MNIST_FGSM_untargeted_eps{eps}"] = rate
    preds = mnist_model(adv).argmax(dim=1)
    save_visualization(mnist_model, mnist_images, adv, mnist_labels, preds,
                       "MNIST", "FGSM_untargeted", is_cifar=False, eps=eps)

    # Targeted FGSM
    adv = fgsm_targeted(mnist_model, mnist_images, mnist_targets, eps)
    rate, s, t = evaluate_attack(mnist_model, mnist_images, mnist_labels, adv, "targeted", mnist_targets)
    print(f"  FGSM Targeted:   {rate:.1f}% ({s}/{t})")
    all_results[f"MNIST_FGSM_targeted_eps{eps}"] = rate
    preds = mnist_model(adv).argmax(dim=1)
    save_visualization(mnist_model, mnist_images, adv, mnist_labels, preds,
                       "MNIST", "FGSM_targeted", is_cifar=False, targets=mnist_targets, eps=eps)

    # Untargeted PGD
    adv = pgd_untargeted(mnist_model, mnist_images, mnist_labels, pgd_k, eps, pgd_step)
    rate, s, t = evaluate_attack(mnist_model, mnist_images, mnist_labels, adv, "untargeted")
    print(f"  PGD Untargeted:  {rate:.1f}% ({s}/{t})")
    all_results[f"MNIST_PGD_untargeted_eps{eps}"] = rate
    preds = mnist_model(adv).argmax(dim=1)
    save_visualization(mnist_model, mnist_images, adv, mnist_labels, preds,
                       "MNIST", "PGD_untargeted", is_cifar=False, eps=eps)

    # Targeted PGD
    adv = pgd_targeted(mnist_model, mnist_images, mnist_targets, pgd_k, eps, pgd_step)
    rate, s, t = evaluate_attack(mnist_model, mnist_images, mnist_labels, adv, "targeted", mnist_targets)
    print(f"  PGD Targeted:    {rate:.1f}% ({s}/{t})")
    all_results[f"MNIST_PGD_targeted_eps{eps}"] = rate
    preds = mnist_model(adv).argmax(dim=1)
    save_visualization(mnist_model, mnist_images, adv, mnist_labels, preds,
                       "MNIST", "PGD_targeted", is_cifar=False, targets=mnist_targets, eps=eps)


# --- CIFAR-10 공격 ---
print("\n" + "=" * 60)
print("Step 4: Running Attacks on CIFAR-10")
print("=" * 60)

for eps in eps_values:
    print(f"\n--- CIFAR-10 eps={eps} ---")

    # Untargeted FGSM
    adv = fgsm_untargeted(cifar_model, cifar_images, cifar_labels, eps)
    rate, s, t = evaluate_attack(cifar_model, cifar_images, cifar_labels, adv, "untargeted")
    print(f"  FGSM Untargeted: {rate:.1f}% ({s}/{t})")
    all_results[f"CIFAR10_FGSM_untargeted_eps{eps}"] = rate
    preds = cifar_model(adv).argmax(dim=1)
    save_visualization(cifar_model, cifar_images, adv, cifar_labels, preds,
                       "CIFAR10", "FGSM_untargeted", is_cifar=True, eps=eps)

    # Targeted FGSM
    adv = fgsm_targeted(cifar_model, cifar_images, cifar_targets, eps)
    rate, s, t = evaluate_attack(cifar_model, cifar_images, cifar_labels, adv, "targeted", cifar_targets)
    print(f"  FGSM Targeted:   {rate:.1f}% ({s}/{t})")
    all_results[f"CIFAR10_FGSM_targeted_eps{eps}"] = rate
    preds = cifar_model(adv).argmax(dim=1)
    save_visualization(cifar_model, cifar_images, adv, cifar_labels, preds,
                       "CIFAR10", "FGSM_targeted", is_cifar=True, targets=cifar_targets, eps=eps)

    # Untargeted PGD
    adv = pgd_untargeted(cifar_model, cifar_images, cifar_labels, pgd_k, eps, pgd_step)
    rate, s, t = evaluate_attack(cifar_model, cifar_images, cifar_labels, adv, "untargeted")
    print(f"  PGD Untargeted:  {rate:.1f}% ({s}/{t})")
    all_results[f"CIFAR10_PGD_untargeted_eps{eps}"] = rate
    preds = cifar_model(adv).argmax(dim=1)
    save_visualization(cifar_model, cifar_images, adv, cifar_labels, preds,
                       "CIFAR10", "PGD_untargeted", is_cifar=True, eps=eps)

    # Targeted PGD
    adv = pgd_targeted(cifar_model, cifar_images, cifar_targets, pgd_k, eps, pgd_step)
    rate, s, t = evaluate_attack(cifar_model, cifar_images, cifar_labels, adv, "targeted", cifar_targets)
    print(f"  PGD Targeted:    {rate:.1f}% ({s}/{t})")
    all_results[f"CIFAR10_PGD_targeted_eps{eps}"] = rate
    preds = cifar_model(adv).argmax(dim=1)
    save_visualization(cifar_model, cifar_images, adv, cifar_labels, preds,
                       "CIFAR10", "PGD_targeted", is_cifar=True, targets=cifar_targets, eps=eps)


# ============================================================
# 6. 결과 요약 테이블 출력
# ============================================================
print("\n" + "=" * 60)
print("Step 5: Summary Table")
print("=" * 60)

datasets_list = ["MNIST", "CIFAR10"]
attacks_list = ["FGSM_untargeted", "FGSM_targeted", "PGD_untargeted", "PGD_targeted"]

for ds in datasets_list:
    print(f"\n{ds} Attack Success Rate (%):")
    print(f"{'Attack':<20} {'eps=0.05':>10} {'eps=0.1':>10} {'eps=0.2':>10} {'eps=0.3':>10}")
    print("-" * 60)
    for atk in attacks_list:
        row = f"{atk:<20}"
        for eps in eps_values:
            key = f"{ds}_{atk}_eps{eps}"
            row += f"{all_results[key]:>10.1f}"
        print(row)

print("\nDone! Visualizations saved in results/ folder.")
