# LightTrack Single-Object Tracker

ဒီ folder က LightTrack နဲ့ပတ်သက်တဲ့ implementation၊ သီးခြား Python environment၊ စမ်းသပ်ရလဒ်နဲ့ အဆင့်လိုက် README မှတ်တမ်းတွေကို စုထားတဲ့နေရာပါ။ Upstream source ကို `upstream/` အောက်မှာ ထည့်ထားပြီး၊ ကျွန်ုပ်တို့ပြင်ဆင်တဲ့ CPU compatibility ပြင်ဆင်ချက်တွေကလည်း အဲဒီ vendored copy ထဲမှာသာ ရှိပါတယ်။ မူရင်း reference project ကို မပြင်ထားပါ။

## အခုအချိန်အထိ ပြီးစီးမှု

| အဆင့် | အခြေအနေ | အကျဉ်းချုပ် |
|---|---|---|
| ၁. ရည်မှန်းချက် / hardware သတ်မှတ်ခြင်း | ပြီး | Single-object tracking; Intel i5-8400, Intel UHD 630, RAM 15 GiB. CPU ကို baseline အဖြစ်သုံးမယ်။ |
| ၂. ဗီဒီယိုစစ်ဆေးပြီး test ကိုရွေးခြင်း | ပြီး | `test4.mp4` သည် 720x1280, 23.976 FPS, 238 frames (~9.9 sec) ဖြစ်ပြီး ကားတစ်စီးကို စတင် box ရွေးလို့ရတယ်။ Ground-truth box annotation မရှိသေး။ |
| ၃. Official model ကို တည်ဆောက်/စစ်ဆေးခြင်း | ပြီး | Official LightTrack-Mobile architecture နဲ့ ပါလာတဲ့ checkpoint ကို CPU ပေါ်တည်ဆောက်ပြီး load အောင် စမ်းထားတယ်; 1,969,397 parameters. |
| ၄. Video inference ချိတ်ဆက်ခြင်း | ပြီး | `run_video.py` မှာ video, ROI ရွေးခြင်း, CPU inference နဲ့ CSV output ပါဝင်တယ်။ |
| ၅. Tuning အတွက် annotation/evaluation | Tool ပြီး; လူက box တွေမှတ်ရန်လို | `annotate_video.py` နဲ့ independent ground-truth box တွေဖန်တီး၊ `evaluate_predictions.py` နဲ့ IoU တွက်နိုင်တယ်။ |
| ၆. Fine-tune / NAS | Data နဲ့ compute အချက်အလက်လို | Tracking box annotation နဲ့ training budget မသတ်မှတ်ရသေး။ NAS က inference တိုင်း auto-pick မဟုတ်ဘဲ သီးခြား training/search ဖြစ်တယ်။ |

## ဒီရွေးချယ်မှုက ဘာလဲ

LightTrack-Mobile က classification detector မဟုတ်ဘဲ Siamese tracker ပါ။ ပထမ frame က target crop ကို template အဖြစ်သိမ်းပြီး၊ နောက် frame တစ်ခုစီမှာ search crop နဲ့ feature ကိုနှိုင်းယှဉ်ကာ classification score map နဲ့ bounding-box regression ကနေ target ရဲ့ တည်နေရာအသစ်ကို ခန့်မှန်းပါတယ်။ အစမှာ user က ROI သတ်မှတ်ပေးရပါတယ်။ ဒီ pipeline က object များစွာကို အလိုအလျောက်ရှာတာ မဟုတ်ပါ။

LightTrack မူရင်း NAS လုပ်ငန်းစဉ်က backbone/head ရွေးချယ်စရာတွေပါဝင်တဲ့ supernet ကို train လုပ်ပြီး evolutionary search နဲ့ validation tracking score နဲ့ compute budget ကိုချိန်ညှိကာ architecture ရှာဖွေပါတယ်။ ဒီ repo ထဲက Mobile architecture/checkpoint က ရှာဖွေပြီးသား model ဖြစ်လို့ inference လုပ်တိုင်း NAS မ run ပါဘူး။ အခု project ရဲ့ ပထမရည်မှန်းချက်က အဲဒီ checkpoint ကို သုံးပြီး tracking အလုပ်လုပ်အောင် စမ်းသပ်ဖို့ဖြစ်ပြီး custom NAS training မဟုတ်ပါ။

## စက်ပေါ်က သိရှိထားတဲ့ကန့်သတ်ချက်

- Linux x86_64, Intel Core i5-8400 (6 cores), RAM ~15 GiB.
- ရှာတွေ့တဲ့ GPU သည် Intel UHD Graphics 630 ဖြစ်ပြီး NVIDIA/CUDA GPU မတွေ့ပါ။ CPU-only PyTorch ကို သီးခြား `.venv` ထဲ install လုပ်ထားတယ်။
- Official upstream က Python 3.6 / PyTorch 1.1 + CUDA10 ဆိုတဲ့ ခေတ်ဟောင်း setup ကိုညွှန်ထားပြီး tracker code ထဲမှာ `.cuda()` ကို hard-code လုပ်ထားတယ်။ ဒီ folder ထဲက copy မှာ CPU device handling နဲ့ Python 3.10/Torch 2 compatibility အတွက် အနည်းငယ်ပြင်ထားတယ်။ မူရင်း source ကို ထိန်းထားဖို့ upstream git history ရှိနေဆဲဖြစ်တယ်။
- CPU FPS ကို လက်တွေ့ run ရလဒ်မထွက်ခင် ခန့်မှန်းမထားပါ။ Upstream paper ရဲ့ mobile GPU FPS ကို ဒီစက်ပေါ် ရလဒ်လို မယူဆပါ။

## Setup

ဒီ workspace မှာ `.venv` ကို ဖန်တီးပြီး inference dependency တွေ install လုပ်ထားကာ model load ကို စမ်းသပ်ပြီးပါပြီ။ Environment အသစ်လုပ်မယ်ဆိုရင် `lighttrack/` folder ထဲကနေ:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

CPU-only PyTorch ရွေးထားလို့ `requirements.txt` မှာ CPU package index ကို သတ်မှတ်ထားတယ်။ Upstream `install.sh` ကို တိုက်ရိုက်မ run ပါနဲ့—CUDA10, Python 3.6 နဲ့ training package အများအပြားကို install လုပ်ဖို့ ရေးထားပြီး ဒီ hardware နဲ့ မကိုက်ပါ။

## Single video ကိုစမ်းရန်

LightTrack wrapper က ROI ရွေးတဲ့ window ဖွင့်ပြီး prediction CSV ကို `outputs/predictions.csv` ထဲမှာ သိမ်းပါတယ်။ `lighttrack/` folder မှ run ပါ:

```bash
source .venv/bin/activate
python run_video.py --video ../ROIBased_ObjectsVerification/videos/test4.mp4
```

- ပထမ frame မှာ ကားတစ်စီးကို mouse နဲ့ box ဆွဲပြီး Enter နှိပ်ပါ။
- `q`: ထွက်ပါ။
- `r`: လက်ရှိ frame မှာ ROI ကို ပြန်ရွေးပြီး tracker ကို reinitialize လုပ်ပါ။
- `--output-video outputs/test4_tracked.mp4` ထည့်ရင် overlay video သိမ်းမယ်။
- `--max-frames 30` ထည့်ရင် အစပိုင်း frames သာ smoke-test လုပ်နိုင်တယ်။
- GUI မရှိတဲ့ session မှာ approximate box ကို `--bbox x,y,width,height --no-display` ဖြင့်ပေးပါ။ ပထမစမ်းသပ်မှုအတွက် test4 ကားပတ်ဝန်းကျင် box ကို `--bbox 334,580,68,155` နဲ့စလို့ရပေမဲ့ အသုံးမပြုခင် frame ထဲမှာ အမှန်တကယ်ကိုက်ညီကြောင်း စစ်ဆေးပါ။
- `--device cpu` က default. `--device cuda` ကို ဒီစက်ပေါ် မရွေးပါနဲ့။

CLI tuning flags: `--window-influence`, `--penalty-k`, `--lr`. Default ကို paper-reproduction VOT2019 setting (`0.225`, `0.007`, `0.616`) မှာထားပြီး အဲဒီတန်ဖိုးတွေက ကိုယ့် video အတွက် အကောင်းဆုံးလို့ မဆိုလိုပါ။

## စမ်းသပ်မှုကို မှန်ကန်စွာလုပ်ရန်

test4 ပေါ်မှာ CPU inference ကို 236 decoded frame အတွက် အပြည့် run လုပ်ခဲ့တယ်။ Tracker update ကိုပဲ တိုင်းတာတဲ့ speed က **25.68 FPS** (38.9 ms/frame) ရတယ်; video decode, color conversion, preview နဲ့ encoding အချိန် မပါပါ။ Output video ရဲ့ အစ၊ အလယ်၊ အဆုံး frame တွေမှာ box က ကားပေါ်မှာပဲ ရှိနေကြောင်း မျက်မြင်စစ်ဆေးခဲ့ပေမဲ့ ဒီဟာက accuracy တိုင်းတာချက် မဟုတ်ပါ။ Video metadata မှာ 238 frames လို့ပြပေမဲ့ decoder က 236 frames ဖတ်နိုင်ခဲ့တယ်။ Ground-truth မရှိသေးလို့ accuracy ကို မသုံးသပ်သေးပါ။ Annotation လုပ်ပြီးမှ IoU/Success တွက်ပါမယ်။

Tuning မလုပ်ခင် target ကို ကိုယ်တိုင်သတ်မှတ်ထားတဲ့ frame အချို့ကို label လုပ်ပါ။ ဥပမာ 10 frame တစ်ခါ box ရွေးပြီး CSV ရေးရန်:

```bash
python annotate_video.py --video ../ROIBased_ObjectsVerification/videos/test4.mp4 --every 10 --output outputs/test4_ground_truth.csv
```

Annotation ပြီးရင် prediction CSV တစ်ခု သို့မဟုတ် အများအပြားကို နှိုင်းယှဉ်ပါ:

```bash
python evaluate_predictions.py --ground-truth outputs/test4_ground_truth.csv --predictions outputs/test4_predictions.csv
```

ဥပမာ `window_influence` ကိုသာပြောင်းပြီး run နှစ်ခုကိုနှိုင်းယှဉ်ရန် (အခြား parameter တွေကို default ထားပါ):

```bash
python run_video.py --video ../ROIBased_ObjectsVerification/videos/test4.mp4 --window-influence 0.18 --output-csv outputs/window_018.csv --no-display --bbox 334,580,68,155
python run_video.py --video ../ROIBased_ObjectsVerification/videos/test4.mp4 --window-influence 0.28 --output-csv outputs/window_028.csv --no-display --bbox 334,580,68,155
python evaluate_predictions.py --ground-truth outputs/test4_ground_truth.csv --predictions outputs/window_018.csv outputs/window_028.csv
```

Parameter တန်ဖိုးပိုကောင်းတာကို **ground-truth IoU/Success နဲ့ FPS နှစ်ခုလုံးကြည့်ပြီးမှ** ရွေးပါ။ Annotation မရှိဘဲ confidence/FPS သာကြည့်ပြီး model tuning ကောင်းတယ်လို့ မသတ်မှတ်ပါနဲ့။

## Tuning / Training / NAS အစီအစဉ်

1. Baseline ကို မူရင်း checkpoint နဲ့ run လုပ်ပြီး CSV/annotated video/FPS မှတ်တမ်းတင်ပါ။
2. Test sequence တစ်ခုစီမှာ representative frame များကို target box နဲ့ annotate လုပ်ပါ။ Validation sequence တွေကို train sequence ကနေ video အလိုက်ခွဲထားပါ။
3. Inference parameter တစ်ခုချင်းစီ (`window_influence`, `penalty_k`, `lr`, search-size configuration) ကို validation မှာပြောင်းပြီး quality နဲ့ speed နှစ်ခုစလုံးတိုင်းပါ။
4. Fine-tune လုပ်ဖို့ object ရွေ့လျားမှုနဲ့ occlusion အမျိုးမျိုးပါဝင်တဲ့ video track တွေကို bounding box နဲ့ annotate လုပ်ဖို့၊ training compute လည်း လိုတယ်။ လက်ရှိ test clip လေးခုကို training data အဖြစ် လုံလောက်တယ်လို့ မသတ်မှတ်နိုင်သေးပါ။
5. Architecture အသစ်ကို အမှန်တကယ်ရှာဖို့လိုမှ NAS လုပ်ပါ။ Supernet pretraining/tracking training, dataset annotation, validation နဲ့ compute budget လိုအပ်တယ်။ ဒီ CPU-only စက်ကို paper ထဲက 8x V100 training environment နဲ့ မနှိုင်းယှဉ်နိုင်ပါ။

## Folder structure

- `run_video.py` — အသုံးပြုသူရွေးတဲ့ ROI ကနေ စတင်တဲ့ LightTrack-Mobile inference wrapper.
- `annotate_video.py` — sparse target ground-truth box ကို သီးခြားမှတ်သားသည့် tool.
- `evaluate_predictions.py` — prediction/ground-truth CSV များအကြား IoU နှင့် success ကို တိုင်းသည့် tool.
- `requirements.txt` — သီးခြား CPU inference လိုအပ်ချက်များ.
- `upstream/` — မူရင်း source, ကြိုတင်ရှာဖွေထားတဲ့ Mobile checkpoint နဲ့ config; CPU/runtime အတွက် ပြင်ဆင်ချက်များ ပါဝင်သည်.
- `outputs/` — CSV နှင့် ရွေးချယ်ထားပါက output video (git ထဲ မထည့်ပါ).
- `.venv/` — Python environment (git ထဲ မထည့်ပါ).

## Source

- Official implementation: [researchmm/LightTrack](https://github.com/researchmm/LightTrack)
- Paper: [LightTrack, arXiv:2104.14545](https://arxiv.org/abs/2104.14545)
- Reference project: `../ROIBased_ObjectsVerification/ROIBased_ObjectsTracker/prototype_python/` (manual OpenCV tracking baseline; LightTrack implementation is separate)
