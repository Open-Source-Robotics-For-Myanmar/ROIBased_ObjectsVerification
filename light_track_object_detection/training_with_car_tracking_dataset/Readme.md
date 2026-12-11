# ကား Tracking အတွက် MobileNetV3-Small Embedding — Training Pipeline

## အရေးကြီး: လက်ရှိအခြေအနေ

ဒီ folder ထဲမှာ dataset ပြင်ဆင်ခြင်း၊ metric-learning training နဲ့ Stage 2 tracker မှာ checkpoint သုံးခြင်းအတွက် code ကို ပြင်ဆင်ထားပါတယ်။ **LaSOT/BDD100K dataset ကို workspace ထဲမှာ မတွေ့ပါ**။ Dataset ကိုမရသေးဘဲ၊ အမှန်တကယ် car dataset နဲ့ model ကို train လုပ်ပြီးပြီလို့ မဆိုနိုင်ပါ။ Python training pipeline ကို dataset မပါဘဲ test လုပ်နိုင်ပေမဲ့ အောက်က download/annotation အဆင့်ပြီးမှသာ တကယ့် training လုပ်နိုင်ပါမယ်။

စက်မှာ Intel i5-8400 CPU၊ 15 GiB RAM၊ NVIDIA CUDA မရရှိကြောင်း စစ်ထားပါတယ်။ Root filesystem မှာ လွတ်နေရာ ~29 GB ပဲရှိနေချိန်မှာ LaSOT/BDD100K ကို download လုပ်ဖို့ မစသင့်ပါ—dataset/image extraction နှင့် checkpoint များအတွက် နေရာမလုံလောက်နိုင်ပါ။ Dataset များကို နေရာလွတ်လုံလောက်သော external drive သို့မဟုတ် အခြား disk တွင်ထားပါ။ Dataset provider ၏ terms/license ကို ကိုယ်တိုင်ဖတ်ပြီး ခွင့်ပြုချက်ရယူပါ; ဒီ repo မှာ dataset ဖိုင်တွေ commit မလုပ်ပါနှင့်။

## ဒီ pipeline က ဘာကို train လုပ်သလဲ၊ ဘာကို မလုပ်သလဲ

ဒီအဆင့်က **MobileNetV3-Small appearance embedding** ကို same physical target ၏ frame မတူသော crop များ နီးစပ်ပြီး၊ မတူသော target များကွာဝေးစေရန် triplet loss ဖြင့် fine-tune လုပ်သည်။ CSV manifest တစ်ခုထဲမှာ target track identity တစ်ခုစီအတွက် frame ပုံနဲ့ bounding box လိုအပ်သည်။ Training က front/side view ပြောင်းခြင်း၊ အလင်း/scale ကွာခြားခြင်းနဲ့ appearance variation အတွက် feature ကို ပိုသင့်လျော်စေရန် ရည်ရွယ်သည်။

ဤ code သည် **Siamese/RPN detector သို့မဟုတ် full motion tracker ကို train မလုပ်ပါ**။ Training ပြီးသော embedding checkpoint ကို Stage 2 ရဲ့ CSRT + MobileNet verifier တွင် သုံးနိုင်သည်။ အရွယ်အစား/အမြန်နှုန်း/ကွေ့သည့်လမ်းကြောင်းအတွက် အဓိက box motion ကို CSRT က ဆက်ကိုင်တွယ်သည်။ Object အကြာကြီးပျောက်ပြီးနောက် ပြန်ရှာရန် global re-detection logic က Stage 2 တွင် မပါသေးပါ; appearance training တစ်ခုတည်းနဲ့ အဲဒီ feature မပေါ်လာပါ။

## ရွေးထားသော dataset များ

1. **LaSOT train split** — အချိန်ရှည် single-object tracking video များနှင့် frame အလိုက် bbox များ။ Viewpoint, scale, occlusion နဲ့ long-term appearance ပြောင်းလဲမှုများအတွက် အသုံးဝင်သည်။ Car-specific categories ရှိသလောက်ကိုသာ ထည့်ရန်အတွက် script default categories က `car`, `truck`, `bus` ဖြစ်သည်; dataset ထဲရှိ category folder အမည်ကို စစ်ပြီး မရှိသည့် category များကို `--categories` မှဖယ်ပါ သို့မဟုတ် dataset မှာရှိသည့်အမည်များကို ထည့်ပါ။
2. **BDD100K MOT train annotations** — driving-scene ထဲက car/truck/bus track များအတွက် domain data ဖြစ်သည်။ Annotation JSON နဲ့ သက်ဆိုင်ရာ extracted frame image များ နှစ်ခုစလုံးလိုသည်။ Frame path စနစ်က download ထုတ်ယူပုံပေါ်မူတည်နိုင်လို့ `--bdd-frame-pattern` နဲ့ လိုက်ညှိပါ။
3. **ကိုယ်ပိုင် video များ** — နောက်တစ်ဆင့်မှာ bush occlusion, front-to-side view, camera နှင့် အလင်းအခြေအနေ တူညီသော video များကို bbox/ID annotation လုပ်ပြီး test set သီးခြားထားပါ။ လက်ရှိ script တွင် ကိုယ်ပိုင် data ကို CSV manifest format နဲ့ထည့်နိုင်သည်။

Official download page များ: [LaSOT](https://cis.temple.edu/lasot/) နှင့် [BDD100K](https://bdd-data.berkeley.edu/). Registration သို့မဟုတ် terms လိုအပ်နိုင်သည်။ Provider ထံမှ ခွင့်ပြုထားသော copy ကို ကိုယ်တိုင် download လုပ်ပြီး အောက်ပါပုံစံနီးပါး စုစည်းပါ။ Dataset tree ကွာနိုင်လို့ script ကိုအရင် စမ်းပြီး frame path မှားပါက pattern/path ကိုပြင်ပါ။

```text
/external/datasets/
  LaSOT/
    airplane/airplane-1/img/00000001.jpg
    airplane/airplane-1/groundtruth.txt
    car/car-1/img/00000001.jpg
    car/car-1/groundtruth.txt
    ...
  BDD100K-MOT/
    labels/box_track_20/train/
      <train-label-file>.json
    images/<video-name>/000000.jpg
```

LaSOT ရဲ့ `groundtruth.txt` ကို frame တစ်ကြောင်းစီ `x,y,width,height` အဖြစ်မျှော်လင့်ထားသည်။ ရှိပါက `absent.label` / `out_of_view.label` ကိုသုံးပြီး target မမြင်ရသော frame များကို appearance training မှဖယ်သည်။ BDD100K JSON ကို video list → frames → objects (`id`, `category`, `box2d`) ပုံစံအဖြစ် ဖတ်သည်။

## Folder ထဲက code

- `prepare_manifest.py` — LaSOT နဲ့ BDD100K annotation ကို common CSV အဖြစ်ပြောင်း၊ invalid/absent bbox များနဲ့ track တိုလွန်းတာများကိုဖယ်သည်။ `--frame-stride` ဖြင့် manifest row အရေအတွက်ကိုလျှော့နိုင်သည်။
- `embedding_model.py` — ImageNet-pretrained MobileNetV3-Small backbone + projection layer + normalized embedding ကို သတ်မှတ်သည်။
- `train_embedding.py` — video အလိုက် train/validation ခွဲ၊ track တူသော positive crop pair နဲ့ track မတူသော negative crop ကို sample လုပ်ကာ TripletMarginLoss ဖြင့် train လုပ်သည်။ Validation video များကို training ထဲမရောစေပါ။ Best validation retrieval accuracy checkpoint ကိုသိမ်းသည်။
- `requirements.txt` — CPU PyTorch/Torchvision, NumPy, OpenCV contrib version များ။
- `.gitignore` — raw data, manifest, checkpoints နှင့် outputs များကို Git ထဲမထည့်ရန်ကာကွယ်သည်။

## အဆင့် 1 — Environment ပြင်ဆင်ခြင်း

Workspace root မှ ရှိပြီးသား `.venv` ကိုသုံးပါ။

```bash
source .venv/bin/activate
python -m pip install -r light_track_object_detection/training_with_car_tracking_dataset/requirements.txt
```

ဒီ project မှာ CPU PyTorch 2.2.2, Torchvision 0.17.2, NumPy 1.26.4 နဲ့ OpenCV contrib 4.10.0 ကို စစ်ထားပါတယ်။ PyTorch/Torchvision ကို CPU wheel တွဲဖက် version နဲ့တပ်ဆင်ဖို့ requirements file မှာ CPU index ထည့်ထားသည်။ `python -c 'import torch, torchvision, cv2; print(torch.__version__, torchvision.__version__, cv2.__version__)'` နဲ့ import စစ်ပါ။

## အဆင့် 2 — Dataset ကို ရယူ/ပြင်ဆင်ခြင်း

LaSOT train archive နဲ့ BDD100K MOT annotation/images ကို official provider ကနေ ကိုယ်တိုင်ရယူပါ။ Validation/test split ကို training label ထဲ မရောပါနှင့်။ Unzip/extract ပြီး external disk path ကိုမှတ်ပါ။ Dataset ရှိပြီးသားဆိုရင် download ထပ်မလုပ်ပါနှင့်။

ဒီစက်ရဲ့ ~29 GB root free space ကို full dataset အတွက် မသုံးပါနှင့်။ `DATA_ROOT` က နေရာလွတ်လုံလောက်သည့် disk ဖြစ်အောင် ဥပမာ:

```bash
export DATA_ROOT=/media/$USER/datasets
```

BDD100K ပုံများကို extract လုပ်ပြီး frame indices သည် labels JSON ရဲ့ `frameIndex` နဲ့ ကိုက်ညီကြောင်း စစ်ပါ။ Default pattern သည် `{video}/{frame:06d}.jpg` ဖြစ်သည်။ သင့် image structure က `<images-root>/<video-name>/000123.jpg` ဆိုလျှင် default နဲ့ကိုက်သည်။ Image files မတွေ့ပါက manifest ထဲ မပါဝင်ဘဲ eligible track/frame အရေအတွက် လျော့နိုင်သည်။

## အဆင့် 3 — CSV manifest တည်ဆောက်ခြင်း

LaSOT ကားဆိုင်ရာ category များသာယူရန် (အမှန်တကယ် folder name များကိုအရင်စစ်ပါ):

```bash
python light_track_object_detection/training_with_car_tracking_dataset/prepare_manifest.py \
  --lasot-root "$DATA_ROOT/LaSOT" \
  --categories car truck bus \
  --frame-stride 3 \
  --min-track-frames 8 \
  --output light_track_object_detection/training_with_car_tracking_dataset/data/lasot_cars.csv
```

BDD100K labels ကိုပါ ထည့်မယ်ဆိုလျှင် (JSON file နဲ့ image tree path ကို ကိုယ့် extraction နဲ့ကိုက်ညီအောင်ပြင်):

```bash
python light_track_object_detection/training_with_car_tracking_dataset/prepare_manifest.py \
  --bdd-labels "$DATA_ROOT/BDD100K-MOT/labels/box_track_20/train/train.json" \
  --bdd-images-root "$DATA_ROOT/BDD100K-MOT/images" \
  --bdd-frame-pattern '{video}/{frame:06d}.jpg' \
  --categories car truck bus \
  --frame-stride 3 \
  --min-track-frames 8 \
  --output light_track_object_detection/training_with_car_tracking_dataset/data/bdd_cars.csv
```

LaSOT နဲ့ BDD100K ကို command တစ်ခုနဲ့ manifest တစ်ခုထဲထုတ်ရန် ဥပမာ:

```bash
python light_track_object_detection/training_with_car_tracking_dataset/prepare_manifest.py \
  --lasot-root "$DATA_ROOT/LaSOT" \
  --bdd-labels "$DATA_ROOT/BDD100K-MOT/labels/box_track_20/train/train.json" \
  --bdd-images-root "$DATA_ROOT/BDD100K-MOT/images" \
  --bdd-frame-pattern '{video}/{frame:06d}.jpg' \
  --categories car truck bus --frame-stride 3 --min-track-frames 8 \
  --output light_track_object_detection/training_with_car_tracking_dataset/data/cars_train_pool.csv
```

Dataset နှစ်ခုလုံးကို manifest တစ်ခုထဲ ပေါင်းလိုလျှင် `--lasot-root` နဲ့ BDD options အားလုံးကို command တစ်ခုတည်းတွင် ပေးနိုင်သည်။ Script ကို တစ်ခုစီ run လုပ်လိုပါက manifest နှစ်ခုထုတ်ပြီး CSV header တစ်ကြိမ်သာထားကာ merge လုပ်ပါ။ CSV fields: `image,x,y,width,height,track_id,video_id,frame_index,category`. Paths များသည် အပြည့်အစုံဖြစ်သည်။

Manifest ပြီးနောက် `Manifest rows`, `Unique tracks`, `Videos` သုံးခုကိုစစ်ပါ။ အရေအတွက် 0 သို့မဟုတ် မျှော်မှန်းထားတာထက် အလွန်နည်းပါက train မလုပ်သေးပါနှင့်—category names, label JSON path, `--bdd-frame-pattern`, image extraction နဲ့ annotation/image frame indexing ကို စစ်ပါ။

`--frame-stride 3` သည် frame ၃ ခုထဲမှ တစ်ခုကိုသာယူပြီး manifest/disk/CPU ပမာဏကိုလျှော့သည်။ Quick pilot အတွက် 5 သို့မဟုတ် 10 သုံးနိုင်သည်။ အမြန်လှုပ်ရှားမှု၊ turn နဲ့ view change သင်ယူဖို့ stride အလွန်ကြီးမထားပါနှင့်။

## အဆင့် 4 — Training smoke test

Dataset ထဲမှာ video-disjoint အနည်းဆုံး track ၂ ခု train split နဲ့ ၂ ခု validation split ရှိကြောင်းအရင်စစ်ပါ။ အောက်က command က pilot ဖြစ်သည်:

```bash
python light_track_object_detection/training_with_car_tracking_dataset/train_embedding.py \
  --manifest light_track_object_detection/training_with_car_tracking_dataset/data/lasot_cars.csv \
  --max-tracks-per-split 16 \
  --epochs 1 --steps-per-epoch 20 --validation-steps 10 --batch-size 4 \
  --output light_track_object_detection/training_with_car_tracking_dataset/checkpoints/pilot.pt
```

ဒီ command က အပြည့်အစုံ training မဟုတ်ပါ။ Manifest/image loader, gradient update, validation နဲ့ checkpoint သိမ်းခြင်း အလုပ်လုပ်ကြောင်း စစ်ဖို့ CPU ပေါ်မှာ run သည့် အသေးစား smoke test ဖြစ်သည်။ Video အလိုက် split လုပ်ခြင်းက train/validation data ရောထွေးမှုကို လျှော့ပေးသည်။ LaSOT မှာ car track နည်းပါက BDD manifest ကိုပါ တစ်ခုတည်းအဖြစ်ပေါင်းပါ သို့မဟုတ် track limit ကိုပြောင်းပါ။

## အဆင့် 5 — Training run

Smoke test အောင်မြင်ပြီးမှ ပိုကြီးသော run လုပ်ပါ။ CPU စက်မှာ အချိန်ကြာနိုင်သည်; တစ်ခါတည်း full dataset မစတင်ဘဲ track/steps/epoch ကို အဆင့်လိုက်တိုးပါ:

```bash
python light_track_object_detection/training_with_car_tracking_dataset/train_embedding.py \
  --manifest light_track_object_detection/training_with_car_tracking_dataset/data/cars_train_pool.csv \
  --epochs 5 --steps-per-epoch 200 --validation-steps 50 --batch-size 8 \
  --threads 4 \
  --output light_track_object_detection/training_with_car_tracking_dataset/checkpoints/mobilenetv3_small_car_embedding.pt
```

Training pool ထဲမှာ train/validation video များ ပါနိုင်သော်လည်း split ကို script က `video_id` အလိုအလျောက်လုပ်သည်။ Video တစ်ခုတည်းရဲ့ frame များ train နဲ့ validation နှစ်ဘက်လုံး မဝင်စေရန် `video_id` တူညီနေဖို့ အရေးကြီးသည်။ Dataset ရဲ့ test annotations ကို manifest ထဲ မထည့်ပါနှင့်။

Script က epoch တစ်ခုစီတွင် `train_triplet_loss`, `val_triplet_loss`, `val_pair_accuracy` ကိုပြသည်။ Checkpoint ကို အကောင်းဆုံး validation pair accuracy ရသော epoch တွင် သိမ်းသည်။ Validation score မြင့်ခြင်းက မမြင်ဖူးသည့် video မှာ tracking accuracy မြင့်ကြောင်း မဆိုလိုပါ; end-to-end video test ကိုလည်း လုပ်ရန်လိုသည်။

## အဆင့် 6 — Stage 2 tracker တွင် checkpoint စမ်းခြင်း

Training checkpoint ကို Stage 2 မှာ `--embedding-checkpoint` ဖြင့်ပေးပါ။

```bash
python light_track_object_detection/lighttrack_stage2/run_video.py \
  --video videos/test4.mp4 \
  --embedding-checkpoint light_track_object_detection/training_with_car_tracking_dataset/checkpoints/mobilenetv3_small_car_embedding.pt \
  --output-video light_track_object_detection/lighttrack_stage2/outputs/test4_trained_embedding.mp4 \
  --output-csv light_track_object_detection/lighttrack_stage2/outputs/test4_trained_embedding.csv
```

ပထမ frame မှာ object ကိုသေချာရွေးပါ။ Checkpoint က MobileNet appearance scoring ကိုပြောင်းပေးပြီး၊ CSRT က box ရွေ့လျားမှုကိုဆက်ကိုင်တွယ်သည်။ ဒီအမိန့်က training folder မှာ checkpoint ဖန်တီးပြီးမှသာ အလုပ်လုပ်မည်။ Untrained baseline ကိုပြန်သုံးရန် `--embedding-checkpoint` မပေးပါနှင့်။ Trained model အတွက် similarity distribution ပြောင်းနိုင်သောကြောင့် `--min-confidence` ကို validation set ပေါ်မှာ ပြန်ညှိပါ။

## အဆင့် 7 — Testing နှင့် သုံးသပ်ခြင်း

1. **Train**: Training video များ။ Positive pair သည် object တူပြီး frame မတူသည့် crop နှစ်ခုဖြစ်သည်။ Negative သည် track ID မတူသော object crop ဖြစ်သည်။
2. **Validation**: Training ထဲမပါသည့် video များ. Hyperparameters နှင့် confidence threshold ရွေးရန်သာသုံးပါ။
3. **Test**: သီးသန့်မထိထားသော video များ. Final result ကို တစ်ကြိမ်သုံးသပ်ပါ; training အတွက်ပြန်မရွေးပါနှင့်။
4. Frame-level ground truth နဲ့ predicted box ကိုတူညီသော frame ID များပေါ်တွင်ချိန်ပြီး IoU/Success တိုင်းပါ။ Re-detection အတွက် target absent/present နှင့် identity continuity ကိုလည်း သီးခြားတိုင်းပါ။
5. Observation ပြဿနာငါးခုအတွက် အထူး test sequence စုပါ: scale သေး/ကြီး, အမြန်နှုန်းတိုး/လျော့, လမ်းကွေ့/camera motion, front→side view, occlusion ပြီးပြန်ပေါ်ခြင်း။ Metric တစ်ခုချင်းစီကို သီးခြား report လုပ်ပါ။

## ကန့်သတ်ချက်များ

- Dataset download, license acceptance, image extraction နဲ့ ground-truth ကို စစ်ဆေးခြင်းကို user က ဆောင်ရွက်ရသည်။ ဒီ workspace တွင် LaSOT/BDD100K ဖိုင်မတွေ့သဖြစ်၍ တကယ့် car data ကို training မလုပ်ရသေးပါ။
- LaSOT က diverse tracking appearance ပေးသော်လည်း driving/car domain ကိုသာမဟုတ်ပါ။ BDD100K MOT နှင့် ကိုယ်ပိုင် annotated traffic clips ဖြည့်ပါ။
- Triplet embedding သည် appearance identity ကို သင်ယူသည်; object location, velocity/turn dynamics, motion blur robustness သို့မဟုတ် long-term re-detection ကို တစ်ခုတည်းနဲ့ မသင်ပေးပါ။ အဲဒီအတွက် tracking architecture/motion/re-detection ကို သီးခြားပြင်ဆင်/လေ့ကျင့်ရမည်။
- CPU-only training သည် GPU ထက်ပိုကြာမည်။ 29 GB free disk နဲ့ LaSOT/BDD100K full copy ကို root partition သို့ download မလုပ်ပါနှင့်။
- Data license/privacy ကိုလိုက်နာပါ။ Downloaded images, labels, archives, checkpoints ကို Git ထဲမတင်ရန် `.gitignore` ထည့်ထားသည်။
