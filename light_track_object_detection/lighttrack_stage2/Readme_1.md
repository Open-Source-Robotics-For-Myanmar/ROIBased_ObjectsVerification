# LightTrack Stage 2 — MobileNetV3-Small စမ်းသပ်မူ

## ရည်ရွယ်ချက်နှင့် လက်ရှိအဆင့်

ဒီ folder သည် Stage 1 ရှိ LightTrack ကို အစားထိုးမပြင်ဘဲ၊ MobileNetV3-Small ကို feature extractor အဖြစ်သုံးသော single-object tracker အသစ်ကို စမ်းသပ်ရန် သီးခြား prototype ဖြစ်သည်။ ပထမ frame တွင် user က ROI သတ်မှတ်ပေးပြီး၊ နောက် frame များတွင် ရွေးထားသော object ၏ visual feature နှင့် နီးစပ်ရာ candidate များကို နှိုင်းယှဉ်သည်။

ယခုအဆင့်တွင် **COCO/VOT စသည့် tracking dataset ဖြင့် train မလုပ်ရသေးပါ**။ Torchvision မှ ImageNet-pretrained MobileNetV3-Small weights ကိုသာ သုံးထားသည်။ ထို့ကြောင့် ဒီအဆင့်သည် model အသစ်၏ inference နဲ့ workflow ကို စမ်းသပ်ရန်ဖြစ်ပြီး၊ ခြုံပုတ်ကွယ်ခြင်း၊ object ပြန်ပေါ်လာခြင်း၊ ဆင်တူပစ္စည်းများကြား identity ကို အမြဲမှန်ကန်စွာခွဲနိုင်ကြောင်း အာမခံသည့် final model မဟုတ်ပါ။ Dataset စုဆောင်းခြင်း၊ training နှင့် သီးခြား testing ကို နောက်အဆင့် folder များတွင် လုပ်ပါမည်။

### Object ပျောက်သွားသည့်အခါ

Candidate feature ၏ initial ROI feature နှင့် cosine similarity သည် `--min-confidence` ထက်ကျလျှင် tracker က လက်ရှိ box ကို ထိန်းထားပြီး **LOST** ဟု ပြသည်။ LOST ဖြစ်ပြီးနောက် အခြားနေရာကို အလိုအလျောက်ရှာမသွား၊ အခြား object သို့လည်း မပြောင်းပါ။ Object ကို ပြန်မြင်ရသည့်အခါ `r` နှိပ်ပြီး ROI ကို ပြန်ရွေးပါ။ ဒီနည်းက မသေချာချိန်မှာ target အသစ်သို့ တိတ်တဆိတ်ပြောင်းခြင်းကို တားပေးသော်လည်း occlusion ပြီးနောက် အလိုအလျောက် recovery မလုပ်ပါ။

## Code လုပ်ဆောင်ပုံအဆင့်ဆင့်

1. `run_video.py` က video ကိုဖွင့်ပြီး ပထမ frame ကိုဖတ်သည်။ `--bbox` မပေးထားလျှင် user က mouse ဖြင့် ROI ဆွဲပြီး Enter နှိပ်သည်။
2. `mobilenet_tracker.py` က ImageNet-pretrained MobileNetV3-Small ကို CPU ပေါ်တင်ပြီး ROI ကို crop/resize လုပ်ကာ ImageNet normalization ပြီးနောက် feature vector ထုတ်ယူသည်။ ထို feature ကို initial identity anchor အဖြစ် သိမ်းထားသည်။ ပထမအကြိမ် run တွင် pretrained weights ကို အင်တာနက်မှ download လုပ်နိုင်ရန်လိုသည်။
3. Frame တစ်ခုစီတွင် နောက်ဆုံးသိထားသော box အနီး candidate ROI ၂၇ ခု (နေရာ ၉ ခု × အရွယ်အစား ၃ မျိုး) ဖန်တီးသည်။ Candidate တစ်ခုစီ၏ MobileNet feature ကို initial anchor နှင့် cosine similarity နှိုင်းယှဉ်ပြီး၊ ကြီးထွား/ကျုံ့ drift မဖြစ်အောင် scale ကို စတင်ရွေးထားသော ROI အရွယ်အစားနားမှာ ထိန်းသည်။
4. အကောင်းဆုံး candidate ၏ anchor similarity က threshold ထက်မနည်းမှ box ကိုရွှေ့သည်။ မမီလျှင် box ကိုမရွှေ့ဘဲ LOST အဖြစ် latch လုပ်ထားသည်။ `r` ဖြင့်သာ user က ROI ပြန်သတ်မှတ်ပြီး tracker ကို ပြန်စနိုင်သည်။
5. Live preview တွင် အစိမ်းရောင် box သည် TRACKING၊ အနီရောင် box သည် LOST ကိုပြသည်။ CSV ထဲတွင် frame နံပါတ်၊ box, confidence နှင့် status ကိုရေးသည်။ `--output-video` ပေးလျှင် box ပါသော annotated video လည်းရေးသည်။

### File-үүдийн үүрэг

- `run_video.py` — command-line arguments, video/ROI, preview, output CSV/video နှင့် reselect ကို စီမံသည်။
- `mobilenet_tracker.py` — MobileNetV3-Small feature extractor, candidate generation, similarity scoring နှင့် LOST latch ကို စီမံသည်။
- `requirements.txt` — CPU PyTorch/Torchvision, NumPy နှင့် OpenCV version များကို သတ်မှတ်သည်။
- `outputs/` — စမ်းသပ်မှုမှ CSV နှင့် ဗီဒီယို output များကို သိမ်းရန်နေရာ။

## Setup

Workspace root ရဲ့ ရှိပြီးသား `.venv` တစ်ခုတည်းကို သုံးပါ။ Linux/macOS မှာ workspace root မှ:

```bash
source .venv/bin/activate
python -m pip install -r light_track_object_detection/lighttrack_stage2/requirements.txt
```

ပထမအကြိမ် model weights download မရပါက အင်တာနက်ချိတ်ဆက်မှု စစ်ပါ။ NVIDIA GPU မရှိသည့် စက်အတွက် default သည် CPU ဖြစ်သည်။ Stage 1 code သို့မဟုတ် checkpoint ကို ဒီ prototype က ပြင်ဆင်/overwrite မလုပ်ပါ။

## Run လုပ်ရန်

Workspace root မှ run ပါ:

```bash
python light_track_object_detection/lighttrack_stage2/run_video.py --video videos/test4.mp4
```

- ပထမ frame ပေါ်လာလျှင် track လုပ်မည့်ကားတစ်စီးကို သေချာဝိုင်းပြီး Enter နှိပ်ပါ။ ROI ကို နောက်ခံအများကြီးမပါအောင်၊ object တစ်ခုတည်းပါအောင် ရွေးပါ။
- `q` — ရပ်ရန်။
- `r` — လက်ရှိ frame မှာ object ကို ပြန်ရွေးပြီး LOST မှ ပြန်စရန်။
- Default CSV: `light_track_object_detection/lighttrack_stage2/outputs/mobilenet_predictions.csv`
- Annotated video သိမ်းရန် `--output-video light_track_object_detection/lighttrack_stage2/outputs/test4_mobilenet.mp4` ထည့်ပါ။
- GUI မသုံးဘဲ smoke-test လုပ်ရန် ဥပမာ:

```bash
python light_track_object_detection/lighttrack_stage2/run_video.py --video videos/test4.mp4 --bbox 334,580,68,155 --no-display --max-frames 5 --output-csv /tmp/stage2_smoke.csv
```

ဒီ box သည် ဥပမာတန်ဖိုးသာဖြစ်ပြီး target နဲ့မကိုက်လျှင် သင့်တော်သည့် `x,y,width,height` ကိုပေးပါ။ `--no-display` သုံးလျှင် `--bbox` မဖြစ်မနေလိုသည်။

## စမ်းသပ်ခြင်းနှင့် tuning

1. ပထမဆုံး `--max-frames 5` သို့မဟုတ် `10` နဲ့ model load၊ video read၊ CSV ရေးခြင်းတို့ကို smoke-test လုပ်ပါ။ ပထမ run တွင် weights download အချိန်ပါနိုင်သည်။
2. GUI နဲ့ video တစ်ခုလုံး run ပြီး ROI သတ်မှတ်ရာမှစ၍ target ပျောက်သည့် frame၊ ပြန်ပေါ်သည့် frame၊ LOST ဖြစ်သည့်အချိန်များကို ကြည့်ပါ။ CSV ရှိ `confidence` နှင့် `status` ကိုလည်း နှိုင်းယှဉ်ပါ။
3. `--min-confidence` သည် cosine-similarity floor ဖြစ်ပြီး dataset နဲ့ calibration မလုပ်ရသေးပါ။ Default `0.80` သည် test4 အပြည့်အစုံ စမ်းသပ်ရာတွင် ရရှိခဲ့သော အနိမ့်ဆုံး score `0.808` ကိုအခြေခံသည့် conservative စတင်တန်ဖိုးသာဖြစ်သည်—အခြား video များအတွက် အတည်ပြု threshold မဟုတ်ပါ။ Threshold တိုးလျှင် false switch လျော့နိုင်သော်လည်း LOST ပိုမိုစောစီးနိုင်သည်။ Threshold လျှော့လျှင် ဆက်လက် track လုပ်နိုင်ချေတိုးသော်လည်း distractor သို့ပြောင်းနိုင်ခြေ ပိုရှိသည်။ စမ်းသပ်ပြီးမှ ပြောင်းပါ၊ confidence ကို accuracy အဖြစ် မယူဆပါနှင့်။
4. `--search-radius` က frame တစ်ခုမှ နောက်တစ်ခုသို့ ရှာမည့် အကွာအဝေးကို target width/height အချိုးဖြင့် သတ်မှတ်သည်။ တိုးလျှင် ရွေ့လျားမှုကြီးကိုလိုက်နိုင်သော်လည်း distractor candidate нэмэгдэнэ။
5. Box accuracy ကို အကဲဖြတ်ရန် ground-truth annotations လိုသည်။ Stage 1 ၏ annotation/evaluation scripts များက ဒီ tracker ကို တိုက်ရိုက်စမ်းသပ်နိုင်မည်ဟု မယူဆပါနှင့်—CSV format နှင့် frame indexing ကို အရင်အတည်ပြုပါ။

## ကန့်သတ်ချက်များနှင့် နောက်အဆင့်

- MobileNetV3-Small ၏ ImageNet weight သည် object classification အတွက်ကြိုသင်ထားခြင်းဖြစ်ပြီး, video tracking/instance identity ကို သီးသန့်မသင်ထားပါ။ Background, bush occlusion နဲ့ ဆင်တူကားများကို ခွဲရာမှာ မှားနိုင်သည်။
- ဒီ prototype က feature similarity ကိုသာသုံးသော baseline ဖြစ်ပြီး learned Siamese tracking head, motion model, online recovery မပါသေးပါ။ LOST latch က အခြား object ဆီ တိတ်တဆိတ်ခုန်ခြင်းကိုကာကွယ်ပေမဲ့ ပျောက်ပြီးနောက် အလိုအလျောက်ပြန်ရှာမပေးပါ။
- ပိုကောင်းအောင်လုပ်ရန် ကိုယ်ပိုင် video များတွင် target box annotation, occlusion/appearance variation ပါသော training data, train/validation/test ခွဲခြားမှုနှင့် threshold calibration လိုအပ်သည်။ Dataset နှင့် training အတွက် နောက်ထပ် folder ကို သီးခြားဖန်တီးပြီးနောက်မှလုပ်ရန် ရည်ရွယ်ထားသည်။
- Stage 1 ရဲ့ `lighttrack_stage1/` ကို ဤစမ်းသပ်မှုကြောင့် မပြင်ပါ။ နှစ်ခုကို တူညီသော video/ROI/ground truth ဖြင့် စမ်းပြီးမှ အရည်အသွေးနဲ့ speed ကို နှိုင်းယှဉ်ပါ။