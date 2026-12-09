# C++ 초음파 빔포밍 비교 프로젝트 설계안 (v0.1)

> 기반 논문
> - Prakash, Manwar, Avanaki, *Evaluation of 10 current image reconstruction algorithms for linear array photoacoustic imaging*, J. Biophotonics 2024 (DAS, UBP, pDAS, DMAS, MV, EIGMV, SLSC, GSC, TR, FD + 가중치 CF/SCF/SNR/SNRD)
> - Perrot, Polichetti, Varray, Garcia, *So you think you can DAS?*, Ultrasonics 2021 (평면파/발산파 DAS, f-number, 음속 최적화, CNR·FWHM)

## 1. 한 줄 컨셉
"PA 논문이 한 10종 비교를 **초음파(pulse-echo, 평면파) 시뮬레이션 + C++ 구현**으로 재현하고, 같은 조건에서 화질·속도·노이즈 내성을 자동으로 측정해 README에 표로 보여주는 저장소."

차별점(포트폴리오 포인트)
1. 시뮬레이터부터 빔포머, 지표, 그림까지 **한 번의 명령으로 재현** (CI가 매번 다시 계산).
2. 시뮬레이터에 **PA 모드(one-way)** 도 넣어서, 같은 코드로 원 논문의 PA 설정과 초음파 설정을 둘 다 비교 → "논문을 그대로 베낀 것"이 아니라 "도메인을 옮겨 검증한 것"이 됨.
3. das.pdf의 교훈(f-number, 음속 오설정)을 **ablation 실험**으로 넣어서 "DAS를 제대로 구현한 기준선" 위에서 비교.

## 2. 구현할 알고리즘과 우선순위

| 단계 | 알고리즘 | 초음파 적용 메모 | 복잡도 |
|---|---|---|---|
| P0 | **DAS** (평면파 다각도 compounding, Hann/Tukey apodization, 동적 f-number) | das.pdf 식 (2)–(3) 그대로. 기준선 | O(N) |
| P0 | **CF 가중 DAS** | 식 (15) | O(N) |
| P1 | **pDAS** (p=2,3) | 식 (7), 후에 p승 복원 + DC 제거 | O(N) |
| P1 | **DMAS / F-DMAS** | 식 (8), 초음파에선 2f0 대역통과 필터(F-DMAS, Matrone 2015)가 필수 | O(N²) → O(N) 트릭 있음 |
| P1 | **MV** (subarray L, diagonal loading, temporal averaging) | 식 (9), Eigen으로 역행렬 | O(L³) |
| P2 | **EIGMV** | 식 (10), 신호 부분공간 투영 | O(L³) |
| P2 | **SLSC** (lag M, kernel 길이) | 식 (11), 초음파 원 논문 Lediju 2011 | O(N·M) |
| P2 | **GSC** | 식 (12) | 가장 느림 |
| P2 | **SCF / SNRD 가중치** | 식 (16)–(19) | O(N) |
| P3 | **FD (f-k migration)** | 평면파용 Stolt f-k (Garcia 2013). PA FD와 같은 계열 | O(N log N) |
| P3 | **UBP** | PA 전용 식. PA 모드에서만 (미분 + 입체각 가중) | O(N) |
| 선택 | **TR** | 파동방정식 솔버 필요 → 2D FDTD 직접 구현 or 제외 | 매우 느림 |

권장: P0–P1을 먼저 끝내서 1차 README를 완성하고, P2–P3를 추가 PR로 쌓는 구조 (커밋 히스토리 자체가 포트폴리오).

## 3. 시뮬레이션 데이터
**추천: 자체 C++ 점산란체 시뮬레이터 + (선택) PICMUS 공개 데이터 검증**

- 자체 시뮬레이터 (`sim/`)
  - 선형 어레이(기본: 128소자, pitch 0.3 mm, f0 5 MHz, 70% 대역폭 → 논문 L7-4와 맞춤), fs 40 MHz 이상
  - 송신: 평면파(-θ..θ, n각도) / 단일소자(SA) / **PA 모드(송신 경로 0, one-way)**
  - 펄스: Gaussian-modulated sinusoid, 소자 directivity(sinc), 1/r 감쇠, 선택적 주파수 감쇠(dB/cm/MHz)
  - 팬텀: (a) 점산란체 격자(해상도), (b) 두 점 간격 스윕(Sparrow 한계, 논문 2.6절), (c) 무에코 낭종 + 스펙클(CNR/gCNR), (d) 논문 Fig.2처럼 5 mm 간격 타깃
  - 노이즈: AWGN SNR -5, -1, 0, 1, 5, 10 dB (논문 2.7절)
  - 장점: MATLAB 없이 CI에서 몇 초 만에 데이터 재생성, 정답(ground truth)을 정확히 앎
- PICMUS (IUS 2016 challenge, 평면파 시뮬레이션/실험 데이터, HDF5): 실데이터로도 돌아간다는 증거. 용량 때문에 CI에선 다운로드 캐시 or 수동 실행.
- Field II / k-Wave: MATLAB 필요 → 비교용 스크립트로만 옵션 제공(필수 아님).

## 4. 화질 지표 (`metrics/`)
- 해상도: 축/측방향 **FWHM** (das.pdf), **Sparrow 한계** (Prakash 2.6절, 두 점 간격 1 μm 스텝)
- 대조도: **CNR**, **gCNR**(nonlinear 빔포머에 공정, Rodriguez-Molares 2020), **SBR**(논문 식 20), 사이드로브 레벨
- 노이즈 내성: SNR별 SBR/gCNR 곡선
- 속도: 이미지 크기별 실행 시간(Google Benchmark), 스레드 수별 스케일링
- 공정성: 논문 Discussion대로 **동일 dynamic range(0–40/60 dB), 동일 ROI, 동일 후처리**를 코드로 고정하고 README에 명시

## 5. 저장소 구조
```
us-beamforming-cpp/
├─ CMakeLists.txt, CMakePresets.json
├─ include/usbf/            # 공개 헤더
│  ├─ core/ (Array2D, Probe, Grid, RFData, io)
│  ├─ sim/  (Simulator, Phantom, Pulse)
│  ├─ beamformers/ (IBeamformer, das, pdas, dmas, mv, eigmv, slsc, gsc, fk, ubp)
│  ├─ weights/ (cf, scf, snrd)
│  ├─ post/ (hilbert/envelope, logcompress, bandpass)
│  └─ metrics/ (fwhm, sparrow, cnr, gcnr, sbr)
├─ src/                    # 구현
├─ apps/                   # CLI: usbf-sim, usbf-beamform, usbf-eval
├─ configs/                # 실험 설정 YAML/JSON (팬텀, 프로브, 알고리즘 파라미터)
├─ tests/                  # GoogleTest: 지연계산, 점 PSF 위치, 지표 정답 검증
├─ bench/                  # Google Benchmark
├─ scripts/                # Python: 그림·표 생성, README 표 자동 갱신
├─ docs/ (DESIGN.md, 알고리즘별 수식 노트, results/*.png)
└─ .github/workflows/ (ci.yml, results.yml)
```
- 공통 인터페이스: `delayed = DelayEngine(rf, probe, grid, tx)` 로 지연된 채널 데이터(픽셀×채널)를 한 번 만들고, 각 빔포머는 `combine(delayed)` 만 다르게 → 공정 비교 + 코드 재사용 + 속도 비교가 "결합 단계" 순수 비용을 보여줌.
- 기술 스택: C++20, CMake ≥3.24, OpenMP, Eigen3(MV/EIGMV), pocketfft(헤더온리, Hilbert/f-k), nlohmann/json, (선택) HDF5. 의존성은 CMake FetchContent로 자동.
- 데이터 포맷: 단순 바이너리 + JSON 메타(.npy 호환 writer) → Python에서 바로 읽기.

## 6. 테스트·CI·자동화
- **ci.yml** (push/PR): Ubuntu gcc·clang + Windows MSVC 빌드, ctest, clang-format 검사, ASan/UBSan 빌드 1개
- **results.yml** (main push / 수동): 시뮬레이션 → 전 알고리즘 빔포밍 → 지표 계산 → 그림 생성 → `docs/results/` 갱신 및 README 표 자동 커밋(또는 GitHub Pages 게시)
- 단위 테스트 예: 단일 점산란체의 DAS 피크가 정답 위치 ±λ/4 이내, CF가 0–1, DMAS 결과 부호/차원, FWHM 함수가 해석적 Gaussian에서 정답과 일치
- 회귀 테스트: 기준 팬텀의 지표가 이전 값 대비 허용 오차 내 (골든 값 JSON)
- 로컬 한 줄: `cmake --preset release && cmake --build --preset release && scripts/run_all.sh`

## 7. README 시각화 계획
1. 알고리즘 × 팬텀 이미지 그리드 (논문 Fig.5/6 대응)
2. 해상도(FWHM, Sparrow) / CNR·gCNR / 시간 막대그래프 (Fig.7/8 대응)
3. SNR별 노이즈 내성 곡선 (Fig.9 대응)
4. 논문 Table 2 스타일 별점 요약표 — PA(논문) vs 초음파(본 프로젝트) 나란히
5. das.pdf ablation: f-number·음속 오설정에 따른 FWHM/CNR 변화

## 8. 마일스톤 (제안)
1. M1: 골격 + CMake/CI + 시뮬레이터(평면파) + DAS/CF + 지표 + 첫 그림
2. M2: pDAS, DMAS(F-DMAS), MV + 벤치마크 + README 표 자동화
3. M3: EIGMV, SLSC, GSC, SCF/SNRD, 노이즈 실험
4. M4: f-k, PA 모드 + UBP, PICMUS 검증, (선택) TR
