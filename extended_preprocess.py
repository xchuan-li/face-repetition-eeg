#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 11:38:05 2026

@author: jaewon
"""
# %% 00 / Imports and data download

import gc
import csv
from pathlib import Path

import numpy as np
import mne
import pooch
from mne.preprocessing import ICA
from IPython import get_ipython

# Spyder에서 그래프를 별도의 창으로 표시하기 위한 설정
try:
    get_ipython().run_line_magic("matplotlib", "qt")
except Exception:
    pass


# 참가자 번호 설정
# 다른 참가자를 분석할 때 이 번호만 변경하면 됨
subject = "01"


# 원본 데이터가 저장될 경로 설정
data_dir = (
    Path.home() / "mne_data" / "ds000117"
    / f"sub-{subject}" / "ses-meg" / "meg"
)


# 한 참가자의 총 6개 run 다운로드
for run in range(1, 7):

    prefix = (
        f"sub-{subject}_ses-meg_"
        f"task-facerecognition_run-{run:02d}"
    )

    # FIF: 실제 EEG/MEG 신호 데이터
    # TSV: 자극 제시 시점 및 실험 조건 정보
    for suffix in ["_meg.fif", "_events.tsv"]:

        file_name = prefix + suffix

        # 이미 다운로드된 파일은 다시 다운로드하지 않음
        if not (data_dir / file_name).exists():

            pooch.retrieve(
                "https://s3.amazonaws.com/openneuro.org/ds000117/"
                f"sub-{subject}/ses-meg/meg/{file_name}",
                known_hash=None,
                fname=file_name,
                path=data_dir,
                progressbar=True
            )

print(f"All runs downloaded for participant {subject}.")

# %% 01 / Prepare directories

# 해당 참가자의 6개 run 파일을 순서대로 불러옴
file_paths = sorted(
    data_dir.glob("*_task-facerecognition_run-*_meg.fif")
)

# 6개의 run이 모두 존재하는지 확인
assert len(file_paths) == 6, "Expected six runs."

print(file_paths)
print("Number of runs:", len(file_paths))


# 참가자별 결과 파일을 구분하기 위한 ID
id_ = f"{subject}_all-runs"


# 기존 전처리 결과를 덮어쓰지 않도록
# EOG를 활용한 새 전처리 결과는 별도 폴더에 저장
destination = Path.cwd() / "preprocessed_eog"

destination.mkdir(parents=True, exist_ok=True)

# %% 02 / Load and concatenate raw data

raw_list = []
events_list = []


# 얼굴 자극에 해당하는 9개 이벤트 코드
# 버튼 입력 등 연구와 관련 없는 이벤트는 제외
event_codes = [5, 6, 7, 13, 14, 15, 17, 18, 19]


# 자극 제시 시간 보정값 (ms)
# 현재는 기존 코드와 동일하게 0으로 설정
# 실제 트리거 지연 보정 여부 확인 후 변경해야 함
event_shift_ms = 0.0


for fif_path in file_paths:

    print("Loading:", fif_path.name)

    # EEG/MEG 원본 데이터 불러오기
    run_raw = mne.io.read_raw_fif(
        fif_path,
        preload=False
    )


    # 해당 run에 대응하는 이벤트 파일 찾기
    event_path = fif_path.with_name(
        fif_path.name.replace("_meg.fif", "_events.tsv")
    )


    # TSV 파일에서 이벤트 정보 불러오기
    event_table = np.genfromtxt(
        event_path,
        delimiter="\t",
        names=True,
        dtype=None,
        encoding="utf-8"
    )


    # 얼굴 자극에 해당하는 이벤트만 선택
    mask = np.isin(
        event_table["value"],
        event_codes
    )


    # 자극 발생 시점을 EEG sample 위치로 변환
    # first_samp를 더해서 MNE의 sample 좌표와 일치시킴
    samples = (
        event_table["sample"][mask].astype(int)
        + run_raw.first_samp
    )


    # 필요한 경우 자극 제시 지연을 sample 단위로 보정
    samples += int(round(
        event_shift_ms / 1000 * run_raw.info["sfreq"]
    ))


    # MNE에서 사용하는 이벤트 배열 형식으로 변환
    # 첫 번째 열: 자극이 발생한 sample 위치
    # 두 번째 열: 이전 이벤트 값
    # 세 번째 열: 현재 이벤트 코드
    events = np.column_stack([
        samples,
        np.zeros(len(samples), dtype=int),
        event_table["value"][mask].astype(int)
    ])

    events_list.append(events)


    # CHANGED:
    # MEG 등 불필요한 채널을 제거하되
    # EEG와 EOG 채널은 모두 유지
    # EOG는 이후 ICA에서 눈 움직임 Artifact를 찾는 데 사용
    run_raw.pick(["eeg", "eog"])

    raw_list.append(run_raw)


# 각 run에 이미 표시된 불량 채널을 통합
# 어느 한 run에서라도 불량으로 표시된 채널은
# 보수적으로 참가자 전체의 bad channel로 처리
all_bads = set()

for run_raw in raw_list:
    all_bads.update(run_raw.info["bads"])

for run_raw in raw_list:
    run_raw.info["bads"] = [
        ch for ch in run_raw.ch_names
        if ch in all_bads
    ]


# 6개의 run을 시간 순서대로 연결
# events_list도 함께 전달하여 연결된 EEG 데이터에 맞게
# 이벤트 sample 위치를 자동으로 조정
raw, events = mne.concatenate_raws(
    raw_list,
    preload=False,
    events_list=events_list,
    on_mismatch="warn"
)


print("Participant:", subject)
print("Concatenated runs:", len(file_paths))
print("Total duration:", raw.n_times / raw.info["sfreq"])
print("Total samples:", raw.n_times)
print("Total stimulus events:", len(events))

del raw_list, events_list, run_raw

# %% 03 / Load data and inspect channels

# 실제 신호 데이터를 메모리로 불러옴
# Filtering, Re-referencing, ICA 등을 수행하기 위해 필요
raw.load_data()


# 각 채널의 이름과 유형을 확인
for name, channel_type in zip(
    raw.ch_names,
    raw.get_channel_types()
):
    print(name, channel_type)


# EEG 채널 인덱스
eeg_picks = mne.pick_types(
    raw.info,
    meg=False,
    eeg=True,
    exclude=[]
)


# EOG 채널 인덱스
eog_picks = mne.pick_types(
    raw.info,
    meg=False,
    eog=True,
    exclude=[]
)


print("Number of EEG channels:", len(eeg_picks))
print("Number of EOG channels:", len(eog_picks))

print("EOG channels:",
      [raw.ch_names[i] for i in eog_picks])

print("Existing bad channels:", raw.info["bads"])


# 실제 EOG 채널이 존재하는지 확인
assert len(eog_picks) > 0, "No EOG channels found."


# EEG 신호를 시각적으로 확인
# 비정상적으로 큰 노이즈가 발생하는 채널이나 구간 검사
# 불량 채널은 그래프에서 채널 이름을 클릭하여 표시 가능
raw.plot(
    duration=10,
    n_channels=20,
    proj=False,
    block=True
)

print("Marked bad channels:", raw.info["bads"])

# %% 04 / Identify the original reference electrode

# EEG 채널만 선택
picks = mne.pick_types(
    raw.info,
    meg=False,
    eeg=True
)


# 원래 참조 전극의 좌표 추출
ref_pos = raw.info["chs"][picks[0]]["loc"][3:6]


# 기존 EEG 전극 중 참조 전극과
# 동일한 위치에 있는 채널이 있는지 확인
ref_name = [
    raw.ch_names[idx]
    for idx in picks
    if np.allclose(
        raw.info["chs"][idx]["loc"][:3],
        ref_pos
    )
]

print("Reference position:", ref_pos)
print("Reference channel:", ref_name)

# %% 05 / Check electrode montage

# Montage는 두피 위 EEG 전극의 실제 위치 정보를 의미
montage = raw.get_montage()


# 데이터셋에 기록된 실제 전극 위치가 있는지 확인
# 위치 정보가 없으면 임의의 전극 위치를 지정하지 않고 중단
if montage is None:
    raise RuntimeError(
        "No electrode montage found."
    )


# 전극 배치를 시각화하여 위치가 적절한지 확인
raw.plot_sensors(
    show_names=True,
    sphere="auto"
)

# %% 06 / Average re-referencing

# EEG 채널 전체의 평균 전위를 새로운 기준으로 사용
# 각 EEG 채널의 신호에서 평균 전위를 빼줌

# EOG 채널은 EEG Average Reference 계산에 포함되지 않음
# bad channel로 지정된 EEG 채널도 평균 계산에서 제외됨

raw.set_eeg_reference(
    ref_channels="average",
    projection=False,
    ch_type="eeg"
)

print("Average reference applied.")

# %% 07 / Filter the continuous signal

# Band-pass filter
# 1 Hz 미만의 느린 신호 변화와
# 70 Hz 이상의 고주파 노이즈를 감소시킴

# EEG와 EOG 모두 필터링하여
# 이후 ICA 성분과 EOG 신호를 비교할 수 있게 함

raw.filter(
    l_freq=1.0,
    h_freq=70.0,
    picks=["eeg", "eog"]
)


# Notch filter
# 전력 공급으로 인해 발생하는 50 Hz 전기적 노이즈 제거
raw.notch_filter(
    freqs=50,
    picks=["eeg", "eog"]
)


# PSD (Power Spectral Density)
# 주파수별 신호의 power를 시각화하여
# Filtering이 적절하게 적용되었는지 확인
raw.compute_psd(
    fmax=100,
    picks="eeg"
).plot(average=True)

# %% 08 / Independent Component Analysis (ICA)

# ICA는 혼합된 EEG 신호를 통계적으로 독립적인
# 여러 성분으로 분리하는 방법

# 뇌 활동과 눈 깜빡임 등의 Artifact를
# 서로 다른 성분으로 분리하기 위해 사용

ica = ICA(

    # 전체 분산의 99.99%를 설명하는 PCA 성분 수를
    # 기준으로 ICA의 성분 개수를 결정
    n_components=0.9999,

    # Extended Infomax 알고리즘 사용
    method="infomax",
    fit_params=dict(extended=True),

    max_iter="auto",

    # 동일한 조건에서 재현 가능한 결과를 얻기 위한 설정
    random_state=0
)


# 불량 채널을 제외한 EEG 채널만 선택
good_eeg_picks = mne.pick_types(
    raw.info,
    meg=False,
    eeg=True,
    eog=False,
    exclude="bads"
)


# ICA 모델을 EEG 데이터에만 학습
# EOG는 ICA 학습 대상이 아니라 Artifact 식별용으로 사용
ica_fit = ica.fit(
    raw,
    picks=good_eeg_picks,
    reject=None,
    reject_by_annotation=True
)

print(ica_fit)

# %% 09 / Identify ocular artifact components

# 불량으로 표시되지 않은 실제 EOG 채널 이름 추출
eog_names = [
    raw.ch_names[i]
    for i in mne.pick_types(
        raw.info,
        meg=False,
        eog=True,
        exclude="bads"
    )
]

print("EOG channels used:", eog_names)

assert len(eog_names) > 0, "No usable EOG channels."


# ICA 성분과 실제 EOG 신호 간의 상관관계를 분석
# 눈 깜빡임이나 안구 움직임과 관련된 성분을 자동 탐색
eog_indices, eog_scores = ica_fit.find_bads_eog(
    raw,
    ch_name=eog_names
)

print("Potential ocular components:", eog_indices)


# ICA 성분별 시간에 따른 신호 변화 시각화
ica_fit.plot_sources(
    raw,
    start=0,
    stop=20
)


# 탐색된 Artifact 성분이 있다면 추가 시각화
if eog_indices:

    # 두피 위에서 해당 성분이 어떻게 분포하는지 확인
    ica_fit.plot_components(
        picks=eog_indices
    )

    # 성분 제거 전후의 EEG 신호 비교
    ica_fit.plot_overlay(
        raw,
        exclude=eog_indices,
        picks="eeg"
    )
    
# %% 10 / Apply ICA and remove EOG channels

# 자동으로 탐색된 ICA 성분을 시각적으로 확인한 후
# 실제 제거할 성분 번호를 콘솔에 입력

print("Suggested components:", eog_indices)

selection = input(
    "Enter confirmed ICA components "
    "(e.g. 0,2 or none): "
).strip()


# 제거할 성분이 없는 경우 none 입력
if selection.lower() == "none":

    confirmed_indices = []

elif selection:

    confirmed_indices = [
        int(x.strip())
        for x in selection.split(",")
    ]

else:

    raise ValueError(
        "Confirm components or explicitly enter none."
    )


# 잘못된 성분 번호가 입력되었는지 확인
assert all(
    0 <= idx < ica_fit.n_components_
    for idx in confirmed_indices
)


# 제거할 것으로 확인된 ICA 성분 지정
ica_fit.exclude = confirmed_indices

print("Excluded ICA components:", ica_fit.exclude)


# Artifact 성분을 제외하여 EEG 신호를 재구성
ica_fit.apply(raw)


# CHANGED:
# ICA가 완료되었으므로 실제 분석에 필요하지 않은
# EOG 채널을 제거하고 EEG 채널만 남김
raw.pick("eeg")


# 불량 EEG 채널 정보 기록
bad_eeg_channels = list(raw.info["bads"])

print("Bad EEG channels:", bad_eeg_channels)


# 불량 EEG 채널이 존재할 경우
# 주변 전극의 신호를 기반으로 해당 채널을 보간
# 참가자 간 동일한 채널 구성을 유지하기 위한 방법
if bad_eeg_channels:

    raw.interpolate_bads(
        reset_bads=True
    )

    # 보간된 채널을 포함하여 평균 참조를 다시 적용
    raw.set_eeg_reference(
        ref_channels="average",
        projection=False
    )


# 최종적으로 EEG 채널만 남아 있는지 확인
print("Remaining channels:", len(raw.ch_names))
print("Channel types:", set(raw.get_channel_types()))

assert len(raw.ch_names) == 70

# %% 11 / Save preprocessed EEG data

# 학습된 ICA 모델 저장
ica_fit.save(
    destination / f"sub_{id_}-ica.fif",
    overwrite=True
)


# 전처리가 완료된 연속 EEG 데이터 저장
# EOG 채널은 포함되지 않음
raw.save(
    destination / f"sub_{id_}_clean_raw.fif",
    overwrite=True
)


# 이후 Epoching에 사용할 이벤트 정보 저장
mne.write_events(
    destination / f"sub_{id_}-eve.fif",
    events,
    overwrite=True
)


# 참가자별 ICA 제거 성분 및 불량 채널 정보 기록
with open(
    destination / f"sub_{id_}_preprocessing_log.txt",
    "w"
) as f:

    f.write(f"Participant: {subject}\n")
    f.write(f"Excluded ICA components: {confirmed_indices}\n")
    f.write(f"Interpolated EEG channels: {bad_eeg_channels}\n")
    f.write(f"Event shift (ms): {event_shift_ms}\n")


print("Saved to:", destination)


# 사용하지 않는 데이터를 메모리에서 삭제
del raw, ica_fit, ica

gc.collect()

# %% 12 / Load cleaned EEG data and events

# Step 11에서 저장한 전처리 완료 EEG 데이터 불러오기
raw = mne.io.read_raw_fif(
    destination / f"sub_{id_}_clean_raw.fif",
    preload=False
)


# 자극 제시 시점과 실험 조건 정보 불러오기
events = mne.read_events(
    destination / f"sub_{id_}-eve.fif"
)


# 분석에 사용할 EEG 채널 및 이벤트 개수 확인
print("Participant:", subject)
print("Number of channels:", len(raw.ch_names))
print("Number of stimulus events:", len(events))

# %% 13 / Epoching and baseline correction

# 데이터셋의 9가지 실험 조건 정의
# 얼굴의 유형과 반복 여부를 기준으로 구분

event_id = {

    "Famous/Initial": 5,
    "Famous/Immediate": 6,
    "Famous/Delayed": 7,

    "Unfamiliar/Initial": 13,
    "Unfamiliar/Immediate": 14,
    "Unfamiliar/Delayed": 15,

    "Scrambled/Initial": 17,
    "Scrambled/Immediate": 18,
    "Scrambled/Delayed": 19

}


# Epoching:
# 연속적인 EEG 신호를 각 자극 제시 시점에 맞춰 분할
# 이를 통해 각각의 trial에 대한 뇌 반응을 분석할 수 있음

epochs = mne.Epochs(

    raw,
    events,
    event_id=event_id,

    # 자극 제시 200 ms 이전부터 시작
    tmin=-0.2,

    # 자극 제시 800 ms 이후까지 포함
    # 연구의 RSA 분석 구간인 250~800 ms를 포함함
    tmax=0.8,

    # Baseline correction:
    # 자극 제시 전 평균 전위를 각 Epoch의 신호에서 빼줌
    # Trial 간 기준 전위의 차이를 감소시키기 위해 사용
    baseline=(-0.2, 0),

    # EEG 채널만 포함
    picks="eeg",

    preload=True,

    # 별도의 SSP projection을 추가로 적용하지 않음
    proj=False,

    # 불량으로 표시된 구간 또는 run 경계와
    # 겹치는 Epoch를 제외
    reject_by_annotation=True

)

print(epochs)
print("Number of epochs:", len(epochs))
print("Epoch time window:", epochs.tmin, epochs.tmax)

# %% 14 / Epoch-level artifact rejection

# Artifact Rejection 이전의 Epoch 수 기록
n_before = len(epochs)


# Peak-to-Peak amplitude 기준 설정
# 한 EEG 채널 내에서 최대 전압과 최소 전압의 차이가
# 150 microvolts를 초과하는 Epoch를 제거

# MNE는 전압의 단위로 Volt를 사용하므로
# 150 microvolts를 150e-6로 표현

reject_criteria = dict(
    eeg=150e-6
)


# ICA 이후에도 남아 있는 큰 움직임이나
# 근육 활동 등의 Artifact가 포함된 Epoch 제거
epochs.drop_bad(
    reject=reject_criteria
)


# Artifact Rejection 이후 Epoch 개수 확인
n_after = len(epochs)

n_rejected = n_before - n_after


# 제거된 Epoch의 비율 계산
rejection_rate = (
    n_rejected / n_before * 100
    if n_before > 0 else 0
)


print("Epochs before rejection:", n_before)
print("Epochs after rejection:", n_after)
print("Rejected epochs:", n_rejected)
print("Rejection rate:", rejection_rate, "%")


# Drop log 시각화
# 어떤 채널 또는 이유 때문에 Epoch가 제거되었는지 확인
epochs.plot_drop_log()

# %% 15 / Check remaining trials per condition

# 각 실험 조건별로 몇 개의 Trial이 남아 있는지 확인
# 특정 실험 조건에서 데이터가 지나치게 많이 제거되었는지 검사

trial_counts = []

for condition, code in event_id.items():

    # 원래 이벤트 수
    before = int(np.sum(
        events[:, 2] == code
    ))

    # 최종적으로 남아 있는 이벤트 수
    after = int(np.sum(
        epochs.events[:, 2] == code
    ))

    # 제거된 이벤트 수
    rejected = before - after

    print(
        f"{condition}: "
        f"{before} -> {after} trials "
        f"({rejected} removed)"
    )

    # 이후 CSV 파일 저장을 위한 결과 기록
    trial_counts.append([
        subject,
        condition,
        before,
        after,
        rejected
    ])


print("Total remaining epochs:", len(epochs))


# 최종 데이터의 구조 확인
# RSA 분석에서 사용할 데이터 차원을 확인하기 위함
print(
    "Data dimensions:",
    len(epochs),
    len(epochs.ch_names),
    len(epochs.times)
)

# 출력 순서:
# Number of trials × Number of channels × Number of time points

# %% 15.1 / Visualize condition-specific evoked responses

# 각 조건에 속하는 Epoch들을 평균하여
# 해당 조건의 평균 ERP 신호 생성

# 우리 연구에서 주요 비교 대상이 되는 조건
conditions_to_plot = [
    "Famous/Initial",
    "Unfamiliar/Initial",
    "Unfamiliar/Immediate",
    "Unfamiliar/Delayed"
]


for condition in conditions_to_plot:

    if len(epochs[condition]) > 0:

        evoked = epochs[condition].average()

        # 조건별 평균 EEG 반응 시각화
        evoked.plot(
            spatial_colors=True,
            titles=condition
        )

# %% 16 / Save final epochs and quality report

# 모든 전처리와 Artifact Rejection이 완료된
# 최종 Epoch 데이터를 FIF 형식으로 저장

epochs.save(
    destination / f"sub_{id_}-epo.fif",
    overwrite=True
)


# 조건별 Trial 수를 CSV 파일로 저장
# 이후 참가자별 데이터 품질을 비교할 때 활용

with open(
    destination / f"sub_{id_}_trial_counts.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Participant",
        "Condition",
        "Original trials",
        "Remaining trials",
        "Rejected trials"
    ])

    writer.writerows(trial_counts)


print("Participant:", subject)
print("Final epochs saved successfully.")
print("Saved to:", destination)


# 다음 참가자를 처리하기 위해 메모리 정리
del raw, epochs, events

gc.collect()


