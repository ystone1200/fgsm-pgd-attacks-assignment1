import torch
import torch.nn as nn


def fgsm_targeted(model, x, target, eps):
    """Targeted FGSM 공격.
    모델이 입력을 target 클래스로 분류하도록 perturbation을 생성한다.

    model  : 학습된 신경망
    x      : 입력 이미지 텐서 (B, C, H, W)
    target : 원하는 (잘못된) 타겟 클래스 레이블
    eps    : perturbation 크기
    return : 적대적 이미지 x_adv
    """
    # 입력 복사 후 gradient 계산 활성화
    x_adv = x.clone().detach().requires_grad_(True)

    # 순전파: 모델 출력 계산
    output = model(x_adv)

    # 타겟 클래스에 대한 손실 계산
    loss = nn.CrossEntropyLoss()(output, target)

    # 역전파: 입력에 대한 gradient 계산
    loss.backward()

    # 적대적 이미지 생성: target 방향으로 이동 (minus sign)
    # loss를 minimize하여 target 클래스에 가까워지게 함
    x_adv = x_adv - eps * x_adv.grad.sign()

    # 유효한 이미지 범위 [0, 1]로 클램핑
    x_adv = torch.clamp(x_adv, 0, 1)

    return x_adv.detach()


def pgd_targeted(model, x, target, k, eps, eps_step):
    """Targeted PGD 공격.
    FGSM을 k번 반복하여 더 강력한 targeted 공격을 수행한다.
    매 step마다 eps-ball 안으로 projection하여 perturbation 크기를 제한한다.

    model    : 학습된 신경망
    x        : 입력 이미지 텐서 (B, C, H, W)
    target   : 원하는 (잘못된) 타겟 클래스 레이블
    k        : 반복 횟수
    eps      : 전체 perturbation 허용 범위
    eps_step : 한 step당 perturbation 크기
    return   : 적대적 이미지 x_adv
    """
    # 원본 이미지 보존 (projection 기준점)
    x_orig = x.clone().detach()

    # 초기 적대적 이미지 = 원본
    x_adv = x.clone().detach()

    for i in range(k):
        # gradient 계산 활성화
        x_adv = x_adv.clone().detach().requires_grad_(True)

        # 순전파 + 손실 계산
        output = model(x_adv)
        loss = nn.CrossEntropyLoss()(output, target)

        # 역전파
        loss.backward()

        # FGSM step: target 방향으로 이동 (minus sign)
        x_adv = x_adv - eps_step * x_adv.grad.sign()

        # eps-ball로 projection: 원본으로부터 eps 범위 이내로 제한
        x_adv = torch.clamp(x_adv, x_orig - eps, x_orig + eps)

        # 유효한 이미지 범위 [0, 1]로 클램핑
        x_adv = torch.clamp(x_adv, 0, 1)

    return x_adv.detach()


def pgd_untargeted(model, x, label, k, eps, eps_step):
    """Untargeted PGD 공격.
    FGSM을 k번 반복하여 더 강력한 untargeted 공격을 수행한다.
    매 step마다 eps-ball 안으로 projection하여 perturbation 크기를 제한한다.

    model    : 학습된 신경망
    x        : 입력 이미지 텐서 (B, C, H, W)
    label    : 올바른 클래스 레이블
    k        : 반복 횟수
    eps      : 전체 perturbation 허용 범위
    eps_step : 한 step당 perturbation 크기
    return   : 적대적 이미지 x_adv
    """
    # 원본 이미지 보존 (projection 기준점)
    x_orig = x.clone().detach()

    # 초기 적대적 이미지 = 원본
    x_adv = x.clone().detach()

    for i in range(k):
        # gradient 계산 활성화
        x_adv = x_adv.clone().detach().requires_grad_(True)

        # 순전파 + 손실 계산
        output = model(x_adv)
        loss = nn.CrossEntropyLoss()(output, label)

        # 역전파
        loss.backward()

        # FGSM step: 정답에서 멀어지도록 이동 (plus sign)
        x_adv = x_adv + eps_step * x_adv.grad.sign()

        # eps-ball로 projection: 원본으로부터 eps 범위 이내로 제한
        x_adv = torch.clamp(x_adv, x_orig - eps, x_orig + eps)

        # 유효한 이미지 범위 [0, 1]로 클램핑
        x_adv = torch.clamp(x_adv, 0, 1)

    return x_adv.detach()


def fgsm_untargeted(model, x, label, eps):
    """Untargeted FGSM 공격.
    모델이 입력을 올바른 클래스로 분류하지 못하도록 perturbation을 생성한다.

    model  : 학습된 신경망
    x      : 입력 이미지 텐서 (B, C, H, W)
    label  : 올바른 클래스 레이블
    eps    : perturbation 크기
    return : 적대적 이미지 x_adv
    """
    # 입력 복사 후 gradient 계산 활성화
    x_adv = x.clone().detach().requires_grad_(True)

    # 순전파: 모델 출력 계산
    output = model(x_adv)

    # 올바른 클래스에 대한 손실 계산
    loss = nn.CrossEntropyLoss()(output, label)

    # 역전파: 입력에 대한 gradient 계산
    loss.backward()

    # 적대적 이미지 생성: 정답에서 멀어지도록 이동 (plus sign)
    # loss를 maximize하여 올바른 클래스에서 벗어나게 함
    x_adv = x_adv + eps * x_adv.grad.sign()

    # 유효한 이미지 범위 [0, 1]로 클램핑
    x_adv = torch.clamp(x_adv, 0, 1)

    return x_adv.detach()
