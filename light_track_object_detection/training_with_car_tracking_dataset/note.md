ပထမအဆင့်တွေကို လုပ်ပြီးပါပြီ။ ဒါပေမဲ့ LaSOT/BDD100K နဲ့ အမှန်တကယ် model training ကို မလုပ်ရသေးပါ။ စစ်ကြည့်ရာမှာ dataset ဖိုင်တွေ workspace ထဲမှာ မရှိသေးပါဘူး။ စက်မှာ CUDA GPU မရှိဘဲ root disk လွတ်နေရာလည်း 29 GB ခန့်သာရှိတာကြောင့် dataset ကို ဒီ disk ထဲ download လုပ်ပြီး training စဖို့ မသင့်တော်ပါ။

Training အတွက် အောက်ပါတို့ကို ပြင်ဆင်ထားပါတယ်။

prepare_manifest.py — LaSOT နဲ့ BDD100K MOT annotation တွေကို common CSV manifest အဖြစ် ပြောင်းပေးပါတယ်။
embedding_model.py — MobileNetV3-Small appearance embedding model ကို သတ်မှတ်ထားပါတယ်။
train_embedding.py — track တူတဲ့ frame များကို နီးစပ်စေပြီး track မတူတာတွေကို ခွဲပေးမယ့် triplet-loss training လုပ်ပါတယ်။ Train/validation ကို video အလိုက် ခွဲထားပါတယ်။
အဆင့်လိုက် dataset ပြင်ဆင်နည်း၊ training smoke test, training run နဲ့ Stage 2 checkpoint အသုံးပြုပုံကို Readme.md မှာ ရေးထားပါတယ်။
Stage 2 က trained checkpoint ကို လက်ခံနိုင်ဖို့ run_video.py:36 ကိုလည်း ထည့်ပြင်ထားပါတယ်။
Pipeline ကို synthetic test data နဲ့စမ်းရာ manifest ဖန်တီးခြင်း၊ CPU ပေါ်မှာ 1 epoch training လုပ်ခြင်း၊ checkpoint သိမ်းခြင်းနဲ့ Stage 2 မှာ checkpoint ဖတ်ခြင်းတွေ အောင်မြင်ပါတယ်။ ဒီစမ်းသပ်မှုဟာ pipeline အလုပ်လုပ်ကြောင်း စစ်တာသာဖြစ်ပြီး၊ car dataset ပေါ်မှာ သင်ထားတဲ့ model မဟုတ်ပါ။ Synthetic validation ရလဒ်ကိုလည်း real-world accuracy လို့ မယူဆရပါ။

အမှန်တကယ် training ဆက်လုပ်ဖို့ LaSOT နဲ့ BDD100K ကို provider ရဲ့ သတ်မှတ်ချက်အတိုင်း ရယူပြီး နေရာလွတ်လုံလောက်တဲ့ external drive မှာထားဖို့ လိုပါတယ်။ ဘယ် folder ထဲ extract လုပ်ထားလဲဆိုတဲ့ path တွေရလာမှ dataset manifest တည်ဆောက်ပြီး real training ကို ဆက်လုပ်နိုင်ပါမယ်။

ဒီ training က MobileNet ရဲ့ appearance matching ကို ပိုကောင်းစေဖို့ဖြစ်ပြီး၊ ပျောက်သွားတဲ့ object ကို အလိုအလျောက်ပြန်ရှာတဲ့စနစ် သို့မဟုတ် full motion tracker ကို သင်ပေးတာ မဟုတ်ပါ။ Stage 2 ရဲ့ CSRT က box ရွေ့လျားမှုကို ဆက်ကိုင်တွယ်မှာဖြစ်ပြီး၊ re-detection ကို သီးခြားအဆင့်အဖြစ် ထပ်လုပ်ရန် လိုပါသေးတယ်။

To be continue on Monday
