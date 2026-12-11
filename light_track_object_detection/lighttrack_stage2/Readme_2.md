# Stage 2 — BBox လှုပ်ရှားမှု ပြင်ဆင်ချက် (CSRT + MobileNetV3-Small)

## တွေ့ရှိခဲ့သော ပြဿနာ

အရင် prototype က frame တစ်ခုစီမှာ လက်ရှိ box နားက offset သေးသေးလေးတွေကိုသာ candidate အဖြစ်စစ်ပြီး၊ MobileNetV3-Small ရဲ့ global pooled feature similarity ကိုကြည့်ကာ အကောင်းဆုံးကိုရွေးပါတယ်။ ဒီ MobileNet က ImageNet classification အတွက် pretrained ဖြစ်ပြီး၊ ROI ရွေ့လျားမှုကိုတိုက်ရိုက်ရှာဖို့ သင်ထားတာမဟုတ်ပါ။ ကားလို ပုံသဏ္ဌာန်/အရောင်နောက်ခံဆင်တူတဲ့အခါ candidate score တွေက မကွဲပြားနိုင်လို့ အလယ်ရှိမူလ box ကိုပဲ အမြဲရွေးပြီး BBox ငြိမ်နေတတ်ပါတယ်။ Target က အဲဒီကန့်သတ်ထားတဲ့ candidate ရှာဖွေဧရိယာကနေ ထွက်သွားရင် နောက်ကလိုက်မမီပါ။ ထို့ပြင် ယခင် preprocessing မှာ OpenCV ပေးတဲ့ BGR image ကို MobileNet ကမျှော်လင့်တဲ့ RGB အဖြစ် မပြောင်းခဲ့တာလည်း pretrained feature အသုံးချမှုကို အားနည်းစေပါတယ်။
## ပြင်ဆင်ထားသော ဖြေရှင်းနည်း

အလုပ်တာဝန်ကို နှစ်ပိုင်းခွဲထားပါတယ်။ **OpenCV CSRT က frame တစ်ခုကနေ နောက်တစ်ခုအထိ object ရွေ့သွားတဲ့နေရာကို ခန့်မှန်းပြီး BBox ကိုရွှေ့ပေးသည်။ MobileNetV3-Small က CSRT အဆိုပြုထားတဲ့ crop ဟာ စတင်ရွေးထားတဲ့ target နဲ့ ဆင်တူနေသေးသလား စစ်ပေးသည်။** MobileNet ကိုယ်တိုင်က BBox coordinate မရွှေ့ပေးပါ။

MobileNet similarity က `--min-confidence` ထက်ကျခြင်း၊ သို့မဟုတ် CSRT update မအောင်မြင်ခြင်းဖြစ်လျှင် လက်ခံထားပြီးသား နောက်ဆုံး BBox မှာရပ်ကာ LOST အဖြစ်ပြသည်။ ဒါကြောင့် target မသေချာချိန်မှာ နောက် object တစ်ခုဆီ တိတ်တဆိတ်မပြောင်းပါ။ `r` နှိပ်ပြီး ROI ကို ပြန်ရွေးမှ tracker ကို ပြန်စတင်နိုင်သည်။ Bush ကွယ်နေစဉ် appearance score ကျလျှင် LOST ဖြစ်နိုင်သည်။ ဒီ prototype မှာ အလိုအလျောက်ပြန်ရှာသည့်စနစ် မပါသေးပါ။

> သတိပြုရန်: MobileNetV3-Small ကို tracking data ဖြင့် မသင်ရသေးပါ။ CSRT သည် အထွေထွေ visual tracker ဖြစ်ပြီး MobileNet appearance စစ်ဆေးမှုက identity drift အချို့ကိုသာ တားပေးနိုင်သည်။ ကြာရှည် occlusion၊ motion blur၊ scale ပြောင်းလဲမှုကြီး သို့မဟုတ် ဆင်တူ object များရှိပါက အပြည့်အဝယုံကြည်စိတ်ချရမည်ဟု မယူဆပါနှင့်။

## Code လုပ်ဆောင်ပုံအဆင့်ဆင့်

1. `run_video.py` က video ကိုဖွင့်ပြီး ပထမ frame ကိုဖတ်သည်။ Mouse နဲ့ target တစ်ခုတည်းကို ROI ဆွဲ၍ Enter နှိပ်ပါ။ `--bbox` ပေးထားလျှင် mouse နဲ့ ROI ရွေးစရာ မလိုပါ။
2. `mobilenet_tracker.py` ရှိ `initialize()` က ရွေးထားသော ROI ပေါ်မှာ CSRT ကိုစတင်ပြီး၊ ထို ROI မှ MobileNet feature vector တစ်ခုထုတ်ကာ identity anchor အဖြစ် သိမ်းသည်။ ImageNet weights မရှိသေးလျှင် ပထမအကြိမ်မှာ download လုပ်သည်။
3. နောက် frame တစ်ခုစီမှာ CSRT ၏ `update()` က ပုံရိပ်ပြောင်းလဲမှုကိုကြည့်ပြီး ရွေ့သွားသော BBox ကို ခန့်မှန်းသည်။ ဒါက အရင် fixed candidate-grid နည်းနှင့်မတူဘဲ တကယ့် motion tracking အပိုင်းဖြစ်သည်။
4. CSRT ခန့်မှန်းထားသော crop မှ MobileNet က feature vector ထုတ်ပြီး initial anchor နဲ့ cosine similarity တွက်သည်။ Score သည် threshold ပြည့်မှသာ BBox အသစ်ကို လက်ခံသည်။
5. CSRT ပျောက်သွားခြင်း သို့မဟုတ် similarity threshold မပြည့်ခြင်းဖြစ်လျှင် နောက်ဆုံးအတည်ပြု BBox ကို ထိန်းထားပြီး LOST ပြသည်။ LOST state မှာ ဆက် update မလုပ်တော့ပါ။ `r` နှိပ်ပြီး ROI အသစ်ရွေးပါက CSRT နဲ့ MobileNet anchor နှစ်ခုစလုံးကို ထိုနေရာမှ ပြန်စတင်သည်။
6. အစိမ်းရောင် box/`TRACKING` သည် လက်ခံထားသော track ဖြစ်ပြီး အနီရောင် box/`LOST` သည် tracking အတည်မပြုနိုင်သည့်အခြေအနေဖြစ်သည်။ CSV မှာ `frame,x,y,width,height,confidence,status` သိမ်းသည်။ `--output-video` ပေးလျှင် box ပါသော video ကို ထုတ်သည်။

### File တစ်ခုစီ၏တာဝန်

- `run_video.py` — command-line arguments, video ဖတ်ခြင်း, ROI ရွေးခြင်း, preview, reselect, CSV/video output တို့ကို ကိုင်တွယ်သည်။
- `mobilenet_tracker.py` — CSRT ကို box ရွေ့လျားမှုခန့်မှန်းရန်သုံးပြီး MobileNetV3-Small ကို appearance စစ်ရန်သုံးသည်။ BGR မှ RGB ပြောင်းခြင်း၊ cosine score နှင့် LOST state တို့ကိုလည်း စီမံသည်။
- `requirements.txt` — CPU PyTorch/Torchvision နှင့် `opencv-contrib-python` ကိုသတ်မှတ်ထားသည်။ CSRT အတွက် OpenCV contrib လိုအပ်သည်။
- `outputs/` — prediction CSV နဲ့ box ပါသော video သိမ်းရန်နေရာ။

## Setup

Workspace root မှ ရှိပြီးသား `.venv` ကို သုံးပါ။

```bash
source .venv/bin/activate
python -m pip install -r light_track_object_detection/lighttrack_stage2/requirements.txt
```

လိုအပ်တဲ့ NumPy/OpenCV/PyTorch CPU package များရှိပြီးသားဖြစ်လျှင် install ထပ်လုပ်စရာမလိုပါ။ CSRT မတွေ့လျှင် shared `.venv` ထဲတွင် `opencv-contrib-python` ရှိကြောင်းစစ်ပါ။ Pretrained weights ကို ပထမဆုံး download လုပ်ချိန်တွင် အင်တာနက်လိုနိုင်သည်။

## စမ်းသပ်ရန်

Workspace root မှ GUI နဲ့ run ပါ:

```bash
python light_track_object_detection/lighttrack_stage2/run_video.py --video videos/test4.mp4
```

- ပထမ frame ပေါ်လာလျှင် ကားတစ်စီးတည်းကိုသာ တင်းတင်းကျပ်ကျပ် ROI ဆွဲပါ။ နောက်ခံ/လမ်းကို အများကြီးမထည့်ပါနှင့်။
- Enter — ROI ကို အတည်ပြုပါ။
- `q` — ထွက်ပါ။
- `r` — target ပျောက်သွားလျှင် လက်ရှိ frame မှာ ROI ပြန်ရွေးပါ။

Box လိုက်သည့် video နှင့် CSV သိမ်းရန်:

```bash
python light_track_object_detection/lighttrack_stage2/run_video.py --video videos/test4.mp4 --output-video light_track_object_detection/lighttrack_stage2/outputs/test4_csrt_mobilenet.mp4 --output-csv light_track_object_detection/lighttrack_stage2/outputs/test4_csrt_mobilenet.csv
```

GUI မရှိသည့် smoke test အတွက် `--bbox` ပေးပါ။ Box အစီအစဉ်မှာ ပထမ frame ရဲ့ `x,y,width,height` ဖြစ်သည်:

```bash
python light_track_object_detection/lighttrack_stage2/run_video.py --video videos/test4.mp4 --bbox 334,580,68,155 --no-display --max-frames 10 --output-csv /tmp/stage2_smoke.csv
```

`--no-display` က စမ်းသပ်မှုအတွက်သာဖြစ်ပြီး preview မပြပါ။ သာမန် run မှာ ဒီ flag မထည့်ပါနှင့်။ ဗီဒီယိုတစ်ခုလုံးကို စမ်းရန် `--max-frames` မပေးပါနှင့်။

### Confidence threshold

`--min-confidence` သည် MobileNet cosine similarity အနည်းဆုံးတန်ဖိုးဖြစ်ပြီး default `0.50` ထားသည်။ CSV ထဲက `confidence` နဲ့ `status` ကိုကြည့်ပါ။ Threshold တိုးလျှင် မတူသည့် object ကို လက်ခံမိမှု လျော့နိုင်သော်လည်း target ပုံစံ/အလင်းပြောင်းသောအခါ LOST စောဖြစ်နိုင်သည်။ Threshold လျှော့လျှင် track ဆက်နိုင်ချေတိုးသော်လည်း CSRT မှားရွေ့သည့်အခါ စစ်ဆေးမှုအားနည်းနိုင်သည်။ `0.50` သည် စတင်စမ်းသပ်ရန်တန်ဖိုးသာဖြစ်ပြီး accuracy အာမခံချက်မဟုတ်ပါ။ Ground-truth data ဖြင့် နောက်ပိုင်း calibration လုပ်ပါ။

```bash
python light_track_object_detection/lighttrack_stage2/run_video.py --video videos/test4.mp4 --min-confidence 0.60
```

## ရလဒ်စစ်ဆေးရန်

1. Full video ကို `--output-video` ဖြင့် run ပါ။ အစ၊ အလယ်၊ အဆုံး frame များမှာ BBox ကကားနောက်ကိုလိုက်သလား၊ bush ကွယ်ချိန် LOST ဖြစ်သလား၊ တခြားကားဆီ ခုန်သွားသလား စစ်ပါ။
2. CSV ရဲ့ `x,y` တန်ဖိုးများ frame အလိုက် ပြောင်းမပြောင်းကြည့်ပါ။ `status` က LOST ဖြစ်ပြီးနောက် box မရွေ့တော့တာသည် freeze protection အလုပ်လုပ်နေတာဖြစ်ပြီး ဆက် track လုပ်နေတာမဟုတ်ပါ။
3. Accuracy တိုင်းဖို့ video တူညီတဲ့ ground-truth bounding box များကို သီးခြားမှတ်သားပြီး frame တူညီမှုကို စစ်ကာ IoU/Success တွက်ပါ။ Confidence သို့မဟုတ် FPS တစ်ခုတည်းနဲ့ accuracy မဆုံးဖြတ်ပါနှင့်။
4. Clip တစ်ခုတည်းက အခြားဗီဒီယိုအတွက် အလုပ်လုပ်ကြောင်း မသက်သေပြပါ။ Bush occlusion, အမြန်ရွေ့လျားမှု, camera shake နဲ့ ဆင်တူကားများပါတဲ့ video များကိုလည်း စမ်းပါ။

## နောက်တစ်ဆင့်

ယခုအဆင့်မှာ inference prototype ကိုသာ စမ်းသပ်ပါ။ နောက်ပိုင်း dataset/training အတွက် သီးခြား folder ဆောက်ပြီး video အလိုက် train/validation/test ခွဲပါ။ Target နဲ့ distractor များကို annotate လုပ်ပြီး occlusion မတူညီသည့် data စုဆောင်းပါ။ MobileNet feature ကို fine-tune လုပ်ပြီး threshold ကို validation set ပေါ်မှာရွေးပါ; test set ကို tuning အတွက် မသုံးပါနှင့်။ Stage 1 နှင့် နှိုင်းယှဉ်ရာတွင် video, initial ROI နဲ့ ground truth တူညီအောင်ထားပါ။

## Training checkpoint ကိုသုံးခြင်း

Training folder က MobileNetV3-Small embedding checkpoint ထုတ်ပြီးနောက် `--embedding-checkpoint` ဖြင့်ပေးပါ။ Checkpoint မပေးထားလျှင် ImageNet-pretrained baseline ကိုသုံးမည်။ Checkpoint သုံးထားသော်လည်း CSRT က motion tracking ကိုဆက်လုပ်ပြီး MobileNet က appearance ကိုစစ်သည်။ Confidence threshold ကို validation video များဖြင့် ပြန်ညှိပါ။

```bash
python light_track_object_detection/lighttrack_stage2/run_video.py \
  --video videos/test4.mp4 \
  --embedding-checkpoint light_track_object_detection/training_with_car_tracking_dataset/checkpoints/mobilenetv3_small_car_embedding.pt
```
