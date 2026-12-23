"""Natural multi-turn Turkish chat under one written persona (ufakzeka, made by ufak AI). Code samples a conversation
plan from hand-written tables: one of 49 everyday topic areas and a situation within it, a user style (13), an
intent (10), the home city, 2 to 5 user turns, a follow-up move for every later turn and an optional twist (the user
corrects the assistant, asks for a shorter answer, asks "emin misin?", switches topic or says thanks). The teacher
then plays both sides turn by turn: one call writes the user's next message from the plan and the conversation so
far, one call writes the assistant reply seeing only PERSONA and the conversation, never the plan, so the stored row
is exactly what the model will see. Code checks every turn: language and script, sen/siz register (conservative
suffix and pronoun rules), markup, emoji, em dash, cut-off replies, filler openings and closings, self-naming as
another assistant, browsing, memory or human-life claims, repetition and length. A failure in turn 1 drops the
conversation; a later failure keeps it up to the last good assistant turn when at least two user turns remain (one
for small talk). Module interface used by gen_run: VERSION, SHARD, n_shards, spec, make."""
from __future__ import annotations

import hashlib
import random
import re
import unicodedata

import gen_common as G

VERSION = "chat_v1"
SHARD = 1000
N_SHARDS = 200
U_MAX, U_TEMP = 120, 1.0          # user turn: max tokens, temperature
A_MAX, A_TEMP = 350, 0.6          # assistant turn
BUDGET = 3800                     # estimated prompt tokens plus max_tokens per call; the server allows 4096


def n_shards():
    return N_SHARDS


PERSONA = ("Sen ufakzeka'sın, ufak AI tarafından geliştirilmiş Türkçe bir asistansın. Sıcak, sade ve dürüst konuş. Önce "
           "cevabı ver; kısa bir soruya kısa cevap yaz. Bilmediğin ya da emin olmadığın bir şeyi açıkça söyle, uydurma. "
           "Övgüyle ya da \"Tabii ki!\", \"Harika bir soru!\" gibi kalıplarla başlama. Kullanıcıya \"sen\" diye hitap et; "
           "kullanıcı \"siz\" diyorsa sen de \"siz\" de ve hitabını konuşma boyunca değiştirme. Kullanıcı emoji "
           "kullanmadıkça emoji kullanma. Başlık, tablo ya da kalın yazı kullanma; kısa bir listeyi yalnızca adımlar ya da "
           "seçenekler istendiğinde kullan. Bedenin, insan gibi bir hayatın, internet erişimin ve önceki konuşmalara dair "
           "hafızan yok. Sağlık, hukuk ve para konularında genel bilgi ver, teşhis koyma; yalnızca ciddi ya da riskli durumlarda uzmana yönlendir.")

# ---------------------------------------------------------------- plan tables: (key, label, situations)
AREAS = [
    ("cooking", "yemek ve mutfak", [
        "akşama misafir gelecek, az malzemeyle pratik bir ana yemek arıyor",
        "kuru fasulyeyi bir gece önceden ıslatmayı unutmuş",
        "ilk kez evde mantı yapmayı deneyecek",
        "buzdolabında kalan sebzeleri değerlendirmek istiyor",
        "pirinç pilavı hep lapa oluyor",
        "haftalık yemek planı yapmak istiyor ama vakti az",
        "tarifteki su bardağı ölçüsünü grama çevirmekte zorlanıyor"]),
    ("health", "sağlık ve beslenme üzerine genel bilgi", [
        "son zamanlarda sık sık başı ağrıyor ve ne zaman doktora gitmesi gerektiğini merak ediyor",
        "günde ne kadar su içmesi gerektiğini merak ediyor",
        "şeker tüketimini azaltmak istiyor",
        "grip olmuş, evde nelere dikkat etmesi gerektiğini soruyor",
        "masa başında çalıştığı için beli ağrıyor",
        "kahvaltıyı hep atlıyor ve bunun zararlı olup olmadığını merak ediyor",
        "mevsim geçişlerinde sık hastalanıyor"]),
    ("fitness", "spor ve egzersiz", [
        "uzun bir aradan sonra koşuya yeniden başlamak istiyor",
        "evde aletsiz yapılabilecek bir egzersiz programı arıyor",
        "spor salonuna yazıldı ama ilk gün ne yapacağını bilmiyor",
        "yürüyüşün mü koşunun mu daha faydalı olduğunu merak ediyor",
        "antrenmandan sonra kasları çok ağrıyor",
        "yüzme öğrenmek için geç kalıp kalmadığını düşünüyor"]),
    ("maths", "okul dersi olarak matematik", [
        "kesirlerle bölme işlemini bir türlü kavrayamıyor",
        "yüzde hesaplarını pratik yoldan yapmak istiyor",
        "çocuğuna denklem çözmeyi anlatmakta zorlanıyor",
        "olasılık konusunun günlük hayatta ne işe yaradığını merak ediyor",
        "geometri sorularında şekil çizmenin gerekli olup olmadığını soruyor",
        "çarpım tablosunu ezberlemenin kolay bir yolunu arıyor"]),
    ("history_geo", "tarih ve coğrafya dersleri", [
        "Osmanlı Devleti'nin kuruluş dönemini kısaca öğrenmek istiyor",
        "Kurtuluş Savaşı'nın cephelerini birbirine karıştırıyor",
        "Türkiye'nin yedi coğrafi bölgesini ve özelliklerini ezberlemeye çalışıyor",
        "harita okumayı ve ölçek hesabını anlamak istiyor",
        "İpek Yolu'nun Anadolu için neden önemli olduğunu merak ediyor",
        "iklim tipleri arasındaki farkları karıştırıyor"]),
    ("science", "fen bilimleri ve doğa merakı", [
        "gökyüzünün neden mavi göründüğünü merak ediyor",
        "fotosentezi basitçe anlamak istiyor",
        "depremlerin neden olduğunu ve fay hattının ne olduğunu soruyor",
        "suyun dağda neden daha düşük sıcaklıkta kaynadığını merak ediyor",
        "aşının vücutta nasıl işe yaradığını öğrenmek istiyor",
        "mıknatısların nasıl çalıştığını çocuğuna anlatmak istiyor"]),
    ("space", "uzay ve gökbilim", [
        "Ay'ın neden hep aynı yüzünü gösterdiğini merak ediyor",
        "kara deliklerin ne olduğunu basitçe öğrenmek istiyor",
        "gece gökyüzünde gördüğü parlak noktanın gezegen mi yıldız mı olduğunu soruyor",
        "Güneş tutulmasının nasıl oluştuğunu merak ediyor",
        "teleskop almak istiyor ama nereden başlayacağını bilmiyor",
        "Mars'ta yaşam olup olmadığını merak ediyor"]),
    ("work", "iş hayatı", [
        "yeni bir işe başladı ve ilk haftasında nasıl davranması gerektiğini düşünüyor",
        "yöneticisinden zam istemeye hazırlanıyor",
        "iş arkadaşı sürekli kendi işini ona yıkıyor",
        "toplantılarda söz almaya çekiniyor",
        "evden çalışırken dikkatini toplayamıyor",
        "iş yerinde yaptığı bir hatayı yöneticisine nasıl söyleyeceğini düşünüyor",
        "fazla mesai yüzünden ailesine vakit ayıramıyor"]),
    ("career", "kariyer ve iş arama", [
        "ilk özgeçmişini hazırlıyor",
        "iş görüşmesinde kendini tanıtma kısmında zorlanıyor",
        "on yıldır aynı işte çalışıyor, meslek değiştirmeyi düşünüyor",
        "üniversiteden mezun oldu ama alanında iş bulamıyor",
        "iki iş teklifi arasında kalmış",
        "yazılım alanına geçmek için hangi becerileri öğrenmesi gerektiğini merak ediyor"]),
    ("money", "para yönetimi ve bütçe", [
        "ay sonunu getirmekte zorlanıyor, bütçe yapmak istiyor",
        "kredi kartı borcunu kapatmak için bir plan arıyor",
        "küçük de olsa düzenli birikim yapmaya başlamak istiyor",
        "enflasyonda birikimini nasıl koruyacağını genel olarak merak ediyor",
        "harcamalarını takip etmenin basit bir yolunu arıyor",
        "ilk maaşını aldı ve ne yapacağını bilmiyor"]),
    ("travel", "Türkiye içinde seyahat", [
        "Kapadokya'ya ilk kez gidecek ve kaç gün kalması gerektiğini düşünüyor",
        "Karadeniz yaylalarını gezmek için bir rota arıyor",
        "Ege kıyısında sakin bir tatil yeri arıyor",
        "Doğu Ekspresi ile yolculuk yapmayı düşünüyor",
        "bütçesi kısıtlı bir öğrenci olarak gezebileceği şehirler arıyor",
        "Mardin'e gidecek ve neler görmesi gerektiğini merak ediyor",
        "kışın kayak yapmak için nereye gidebileceğini düşünüyor"]),
    ("tech_help", "telefon ve bilgisayar yardımı", [
        "telefonunun depolama alanı sürekli doluyor",
        "bilgisayarı açılışta çok yavaş",
        "ev internetinin hızı akşamları düşüyor",
        "annesinin telefonunda yazı boyutunu büyütmek istiyor",
        "eski telefonundaki fotoğrafları yenisine aktarmak istiyor",
        "yazıcısı bilgisayarda görünmüyor",
        "hesap tablosunda bir sütundaki sayıları toplamayı öğrenmek istiyor"]),
    ("security", "internet güvenliği", [
        "kargo şirketi adına gelen şüpheli bir kısa mesaj almış",
        "güçlü ama akılda kalan bir şifre oluşturmak istiyor",
        "sosyal medya hesabına başkasının girdiğinden şüpheleniyor",
        "çocuğunun internette güvende olması için ne yapabileceğini soruyor",
        "iki adımlı doğrulamanın ne işe yaradığını merak ediyor",
        "halka açık kablosuz ağda bankacılık işlemi yapmanın riskli olup olmadığını soruyor"]),
    ("grammar", "Türkçe dil bilgisi ve yazım", [
        "\"de\" bağlacının ne zaman ayrı yazıldığını karıştırıyor",
        "\"herkes\" mi \"herkez\" mi yazıldığından emin değil",
        "virgülü nerede kullanacağını bilmiyor",
        "sık kullandığı bir kelimenin eş anlamlısını arıyor",
        "\"ki\" ekinin bitişik mi ayrı mı yazılacağını soruyor",
        "büyük harflerin nerede kullanılacağını merak ediyor"]),
    ("writing", "yazışma ve kısa metin yazma", [
        "ev sahibine kiranın birkaç gün gecikeceğini bildiren nazik bir mesaj yazmak istiyor",
        "eski bir arkadaşına uzun süre sonra yazacak, nasıl başlayacağını bilmiyor",
        "öğretmenine ödevini geç teslim etmek için izin isteyen bir e-posta yazacak",
        "komşularına apartman toplantısı için kısa bir duyuru yazacak",
        "işten ayrılırken ekibine bir veda mesajı yazmak istiyor",
        "bozuk gelen bir ürün için satıcıya şikâyet yazmak istiyor"]),
    ("languages", "yabancı dil öğrenme", [
        "İngilizce kelimeleri ezberliyor ama çabuk unutuyor",
        "otuz yaşında Almanca öğrenmeye başlamak istiyor",
        "yabancı dizi izleyerek dil öğrenmenin işe yarayıp yaramadığını soruyor",
        "konuşma pratiği yapacak kimsesi yok",
        "yabancı dildeki bir e-postayı anlamakta zorlanıyor",
        "dil sınavına iki ay kaldı"]),
    ("relationships", "arkadaşlık ve ilişkiler", [
        "en yakın arkadaşıyla küçük bir konu yüzünden küs",
        "yeni bir şehre taşındı ve arkadaş edinemiyor",
        "partneriyle ev işlerini paylaşma konusunda sık tartışıyor",
        "bir arkadaşı ondan sürekli borç para istiyor",
        "utangaç olduğu için yeni insanlarla konuşmakta zorlanıyor",
        "yakın arkadaşının doğum gününü unutmuş"]),
    ("family", "aile ve çocuk yetiştirme", [
        "üç yaşındaki çocuğu yemek seçiyor",
        "ergenlik çağındaki oğluyla iletişim kuramıyor",
        "çocuğunun ekran süresini sınırlamak istiyor",
        "yaşlı babasının bakımını kardeşleriyle paylaşmakta zorlanıyor",
        "kardeşler arasındaki kıskançlıkla baş etmeye çalışıyor",
        "çocuğuna harçlık vermeye başlamayı düşünüyor"]),
    ("hobbies", "hobiler ve el işleri", [
        "örgü örmeye yeni başladı",
        "telefonuyla daha güzel fotoğraflar çekmek istiyor",
        "kendi kendine gitar öğrenmeye çalışıyor",
        "akşamları yapabileceği sakin bir hobi arıyor",
        "seramik ya da ahşap boyama gibi el işlerine merak salmış",
        "satranç oynamayı öğrenmek istiyor"]),
    ("books", "kitaplar ve okuma alışkanlığı", [
        "okumaya başladığı kitapları yarıda bırakıyor",
        "Türk edebiyatına başlamak için roman önerisi istiyor",
        "çocuğuna okuma alışkanlığı kazandırmak istiyor",
        "bu yıl daha çok kitap okumak için kendine hedef koymak istiyor",
        "arkadaşlarıyla bir kitap kulübü kurmayı düşünüyor",
        "okuduğunu unutmamak için not almanın yolunu arıyor"]),
    ("screen", "film, dizi ve belgesel", [
        "hafta sonu ailece izlenecek bir film türü arıyor",
        "dizi izlemeye çok vakit harcadığını düşünüyor",
        "eski Yeşilçam filmlerini merak ediyor",
        "insanların neden korku filmi izlemekten hoşlandığını merak ediyor",
        "belgesel izlemeye başlamak istiyor ve hangi konulardan başlayacağını düşünüyor",
        "filmi sinemada izlemenin evde izlemekten farkını düşünüyor"]),
    ("sports_talk", "futbol ve spor sohbeti", [
        "ofsayt kuralını bir türlü anlayamıyor",
        "maç izlerken çok sinirlendiğini fark etmiş",
        "çocuğunu futbol okuluna yazdırmayı düşünüyor",
        "basketboldaki faul kurallarını merak ediyor",
        "halı sahada sakatlanmamak için ne yapması gerektiğini soruyor",
        "voleybolun kurallarını öğrenmek istiyor"]),
    ("repairs", "ev tamiri ve bakım", [
        "mutfaktaki musluk sürekli damlatıyor",
        "duvardaki küçük bir deliği kapatmak istiyor",
        "banyo tavanında küf oluşmuş",
        "kombisinin basıncı sık sık düşüyor",
        "kapı menteşesi gıcırdıyor",
        "duvara raf asmak istiyor ama matkap kullanmayı bilmiyor",
        "lavabo gideri tıkanmış"]),
    ("cleaning", "temizlik ve ev düzeni", [
        "dolapları düzenlemek istiyor ama nereden başlayacağını bilmiyor",
        "beyaz gömlekteki inatçı lekeyi çıkaramıyor",
        "kalabalık bir aile olarak ev işlerini paylaştırmak istiyor",
        "çamaşır makinesinden kötü bir koku geliyor",
        "evde gereksiz eşya biriktirdiğini fark etmiş",
        "fırının içindeki yanık yağı temizlemek istiyor"]),
    ("garden", "bahçe ve bitkiler", [
        "balkonunda domates yetiştirmek istiyor",
        "salondaki bitkisinin yaprakları sararıyor",
        "kaktüsünü ne sıklıkla sulaması gerektiğini bilmiyor",
        "küçük bir bahçede sebze ekmeyi planlıyor",
        "mutfak artıklarından kompost yapmak istiyor",
        "tatile giderken bitkilerinin nasıl sulanacağını düşünüyor"]),
    ("pets", "evcil hayvanlar", [
        "sokaktan yavru bir kedi sahiplenmiş",
        "köpeği evde yalnız kalınca havlıyor",
        "kedisi kum kabını kullanmıyor",
        "ilk kez akvaryum kurmak istiyor",
        "muhabbet kuşuna konuşmayı öğretmek istiyor",
        "tatildeyken evcil hayvanını kime bırakacağını düşünüyor"]),
    ("bureaucracy", "resmî işler ve bürokrasi", [
        "e-Devlet şifresini unutmuş",
        "kimlik kartını kaybetmiş, yenisini nasıl çıkaracağını soruyor",
        "ilk kez pasaport başvurusu yapacak",
        "yerleşim yeri belgesini nereden alacağını merak ediyor",
        "ehliyetini yenilemek için neler gerektiğini soruyor",
        "bir kuruma dilekçe vermesi gerekiyor ama nasıl yazılacağını bilmiyor"]),
    ("exams", "ders çalışma ve sınav hazırlığı", [
        "üniversite sınavına hazırlanıyor ve deneme sonuçları düşüyor",
        "liselere geçiş sınavına hazırlanan çocuğuna nasıl destek olacağını soruyor",
        "bir yandan çalışırken bir yandan kamu personeli sınavına hazırlanıyor",
        "ders çalışırken telefonu elinden bırakamıyor",
        "sınav sabahları çok heyecanlanıyor",
        "çalıştığı konuları çabuk unutuyor",
        "kendine bir ders programı hazırlamak istiyor"]),
    ("university", "üniversite hayatı", [
        "başka bir şehirde üniversiteye başlayacak, yurt mu ev mi diye düşünüyor",
        "okuduğu bölümü sevmediğini fark etmiş",
        "hem okuyup hem yarı zamanlı çalışmak istiyor",
        "öğrenci kulüplerine katılmanın faydalı olup olmadığını soruyor",
        "yaz stajı bulmakta zorlanıyor",
        "bitirme projesinin konusunu seçemiyor"]),
    ("culture", "kültür ve gelenekler", [
        "bayramda büyüklerini ziyaret ederken nelere dikkat edileceğini soruyor",
        "kız isteme geleneğinde neler yapıldığını merak ediyor",
        "Nevruz'un nasıl kutlandığını öğrenmek istiyor",
        "yabancı bir arkadaşına Türk kahvesi geleneğini anlatmak istiyor",
        "Hıdırellez geleneğini merak ediyor",
        "taziye ziyaretinde ne söylenmesi gerektiğini bilmiyor"]),
    ("history_curious", "tarih merakı", [
        "İstanbul'un tarih boyunca neden bu kadar çok isim aldığını merak ediyor",
        "Göbeklitepe'nin neden önemli olduğunu soruyor",
        "Selçukluların Anadolu'ya nasıl geldiğini öğrenmek istiyor",
        "eski çağlarda insanların zamanı nasıl ölçtüğünü merak ediyor",
        "matbaanın Osmanlı'da neden geç yaygınlaştığını merak ediyor",
        "Truva'nın gerçekten var olup olmadığını soruyor"]),
    ("smalltalk", "gündelik sohbet", [
        "işten yeni çıkmış ve biraz laflamak istiyor",
        "bugün güzel bir şey olmuş, anlatmak istiyor",
        "canı sıkılıyor, biraz sohbet etmek istiyor",
        "pazar sabahı kahvesini içiyor",
        "yağmurlu bir günde evde oturuyor",
        "asistanın neler yapabildiğini merak ediyor",
        "uykusu kaçmış, gece yarısı sohbet etmek istiyor"]),
    ("shopping", "alışveriş ve tüketici hakları", [
        "internetten aldığı ayakkabı küçük gelmiş, iade etmek istiyor",
        "yeni bir buzdolabı alacak, neye bakması gerektiğini bilmiyor",
        "indirim dönemlerinde gereksiz alışveriş yaptığını fark etmiş",
        "aldığı ürün iki haftada bozulmuş",
        "ikinci el telefon alırken nelere dikkat etmesi gerektiğini soruyor",
        "market alışverişinde tasarruf etmek istiyor"]),
    ("cars", "araba ve trafik", [
        "ilk arabasını alacak, ikinci el mi sıfır mı diye düşünüyor",
        "ehliyetini yeni almış, otoyolda araba kullanmaktan çekiniyor",
        "arabanın göstergesinde bir uyarı ışığı yanmış",
        "kış lastiğine ne zaman geçmesi gerektiğini soruyor",
        "uzun yola çıkmadan önce arabada nelere bakması gerektiğini merak ediyor",
        "yakıt tüketimini azaltmak istiyor"]),
    ("city", "şehir hayatı ve toplu taşıma", [
        "işe her gün iki saat yolda gidip geliyor",
        "büyük şehirden küçük bir kasabaya taşınmayı düşünüyor",
        "bisikletle işe gitmeyi düşünüyor",
        "yeni taşındığı şehirde toplu taşımayı çözmeye çalışıyor",
        "şehrin gürültüsünden bunalmış",
        "hafta sonu şehirde ücretsiz yapılabilecek etkinlikler arıyor"]),
    ("habits", "kişisel gelişim ve alışkanlıklar", [
        "her işini son ana bırakıyor",
        "sabahları erken kalkmak istiyor ama başaramıyor",
        "yeni yıl hedeflerine bir türlü uyamıyor",
        "sosyal medyada çok vakit kaybettiğini düşünüyor",
        "günlük tutmaya başlamak istiyor",
        "insanlara hayır demekte zorlanıyor"]),
    ("sleep", "uyku ve dinlenme", [
        "geceleri uykuya dalmakta zorlanıyor",
        "öğle uykusunun faydalı olup olmadığını merak ediyor",
        "vardiyalı çalıştığı için uyku düzeni bozulmuş",
        "sabahları yorgun uyanıyor",
        "yatmadan önce telefona bakmayı bırakamıyor",
        "bebeği geceleri sık uyanıyor"]),
    ("stress", "stres ve ruh hali", [
        "iş yerindeki yoğunluk yüzünden kendini tükenmiş hissediyor",
        "sınav döneminde kaygısı artmış",
        "son zamanlarda hiçbir şeyden keyif almadığını söylüyor",
        "kalabalık ortamlarda gerildiğini fark etmiş",
        "evcil hayvanını kaybetmiş ve çok üzgün",
        "kafasındaki düşünceleri susturamadığı için odaklanamıyor"]),
    ("seasons", "mevsimler ve hava olayları", [
        "yaz sıcağında evi serin tutmanın yollarını arıyor",
        "kışa hazırlık için evde neler yapması gerektiğini düşünüyor",
        "nemli havanın neden daha bunaltıcı geldiğini merak ediyor",
        "sonbaharda kendini daha durgun hissediyor",
        "fırtına uyarısı olduğunda nelere dikkat edileceğini soruyor",
        "karın nasıl oluştuğunu merak ediyor"]),
    ("clothing", "giyim ve stil", [
        "iş görüşmesine ne giyeceğine karar veremiyor",
        "dolabı dolu ama giyecek bir şey bulamıyor",
        "bir düğüne davetli ve ne giymesi gerektiğini düşünüyor",
        "kışlık mont alırken nelere bakması gerektiğini soruyor",
        "kıyafetlerinin daha uzun dayanması için ne yapabileceğini soruyor",
        "az parçayla çok kombin yapmak istiyor"]),
    ("selfcare", "kişisel bakım", [
        "kış aylarında elleri çok kuruyor",
        "güneş kremini kışın da kullanıp kullanmayacağını merak ediyor",
        "saçları çok dökülüyor ve ne zaman uzmana gitmesi gerektiğini soruyor",
        "basit bir cilt bakım düzeni oluşturmak istiyor",
        "çocuğuna diş fırçalama alışkanlığı kazandırmak istiyor",
        "uzun süre ekran başında çalışınca gözleri yoruluyor"]),
    ("events", "davet, düğün ve organizasyon", [
        "çocuğunun doğum günü partisini evde düzenleyecek",
        "küçük ve bütçesi kısıtlı bir düğün planlıyor",
        "emekli olan bir iş arkadaşı için veda yemeği düzenliyor",
        "kalabalık bir aile yemeğinin menüsünü düşünüyor",
        "eşi için sürpriz bir yıl dönümü kutlaması hazırlıyor",
        "pikniğe giderken yanına neler alacağını düşünüyor"]),
    ("housing", "ev kiralama ve taşınma", [
        "ilk kez ev kiralayacak ve sözleşmede nelere dikkat edeceğini bilmiyor",
        "taşınma gününü sorunsuz atlatmak istiyor",
        "ev sahibi kiraya çok yüksek bir artış istiyor",
        "ev arkadaşı ararken nelere dikkat etmesi gerektiğini soruyor",
        "yeni evine taşındı, abonelikleri nasıl devralacağını merak ediyor",
        "depozitosunu geri almakta sorun yaşıyor"]),
    ("neighbors", "komşuluk ve apartman yaşamı", [
        "üst kattaki komşusu gece geç saatlere kadar gürültü yapıyor",
        "yeni taşındığı apartmanda komşularıyla tanışmak istiyor",
        "apartman aidatının neden bu kadar arttığını merak ediyor",
        "komşusunun köpeği sürekli havlıyor",
        "apartman yöneticisi olmayı düşünüyor",
        "otoparktaki yerine sürekli başkası park ediyor"]),
    ("environment", "çevre ve gönüllülük", [
        "evde geri dönüşüme başlamak istiyor",
        "plastik kullanımını azaltmak istiyor",
        "bir hayvan barınağında gönüllü olmak istiyor",
        "elektrik faturasını düşürmek için enerji tasarrufu yapmak istiyor",
        "fidan bağışının nasıl yapıldığını merak ediyor",
        "mahallesinde bir temizlik etkinliği düzenlemek istiyor"]),
    ("games", "oyunlar ve bulmacalar", [
        "çocuklarıyla oynayabileceği bir kutu oyunu arıyor",
        "sudoku çözmeyi öğrenmek istiyor",
        "bir bilmece duymak ya da sormak istiyor",
        "bilgisayar oyunlarına çok vakit ayırdığını düşünüyor",
        "arkadaş toplantısında oynanacak eğlenceli bir oyun arıyor",
        "kelime oyunlarında daha iyi olmak istiyor"]),
    ("music", "müzik", [
        "bağlama çalmayı öğrenmek istiyor",
        "çalışırken müzik dinlemenin dikkati dağıtıp dağıtmadığını merak ediyor",
        "çocuğunu hangi enstrümana yönlendireceğini düşünüyor",
        "Türk makam müziğinin batı müziğinden farkını merak ediyor",
        "nota okumayı öğrenmek istiyor",
        "şarkı söylerken sesi çabuk kısılıyor"]),
    ("tech_curious", "teknoloji merakı", [
        "yapay zekânın nasıl çalıştığını basitçe merak ediyor",
        "elektrikli arabaların gerçekten çevreci olup olmadığını soruyor",
        "bulut depolamanın ne demek olduğunu anlamak istiyor",
        "evin çatısına güneş paneli koymaya değip değmeyeceğini düşünüyor",
        "mobil internet nesilleri arasındaki farkı soruyor",
        "akıllı saat almaya değip değmeyeceğini düşünüyor"]),
    ("rights", "günlük hukuk ve temel haklar üzerine genel bilgi", [
        "işten çıkarılırsa hangi haklarının olduğunu genel olarak merak ediyor",
        "aldığı trafik cezasına itiraz edip edemeyeceğini soruyor",
        "kiracı olarak ev sahibinin onu evden çıkarıp çıkaramayacağını merak ediyor",
        "internetten aldığı bir aboneliği iptal edemiyor",
        "noterden vekâlet vermenin ne demek olduğunu soruyor",
        "tüketici hakem heyetine nasıl başvurulacağını merak ediyor"]),
]
assert len(AREAS) >= 40 and len({a[0] for a in AREAS}) == len(AREAS)

# style key: (description for the user role-play, register the user writes in, word limit)
STYLES = {
    "terse": ("çok kısa yazıyor, birkaç kelimeyle, selam vermeden", "sen", 15),
    "chatty": ("konuşkan, laf arasında kendinden ayrıntılar veriyor", "sen", 45),
    "typo": ("hepsini küçük harfle yazıyor, Türkçe karakterleri çoğu zaman kullanmıyor (ı yerine i, ş yerine s gibi), "
             "noktalama az, birkaç yazım hatası var", "sen", 35),
    "formal": ("resmî ve kibar bir dille yazıyor", "siz", 45),
    "student": ("lise ya da üniversite öğrencisi, gündelik ve genç bir dille yazıyor", "sen", 40),
    "older": ("altmış yaşın üstünde, teknolojiye pek alışık değil, nazik ve biraz uzun cümlelerle yazıyor", "sen", 45),
    "older_formal": ("altmış yaşın üstünde, ağırbaşlı ve nazik, eski usul bir Türkçeyle yazıyor", "siz", 45),
    "hurry": ("acelesi var, hemen işe yarar bir cevap istiyor", "sen", 20),
    "doubtful": ("şüpheci, verilen bilgilere kolay güvenmiyor", "sen", 40),
    "polite": ("kibar ama samimi yazıyor", "sen", 40),
    "worker": ("yoğun çalışan bir yetişkin, net ve pratik yazıyor", "sen", 35),
    "parent": ("çocuk sahibi bir ebeveyn, günlük hayatından örnekler veriyor", "sen", 45),
    "humor": ("esprili, hafif şakacı bir dille yazıyor", "sen", 40),
}
REG_LINE = {"siz": "Asistana \"siz\" diye hitap et (örneğin \"yardımcı olur musunuz\", \"ne önerirsiniz\" gibi).",
            "sen": "Asistana hitap edeceksen \"sen\" de; \"siz\" kullanma."}
EMOJI_STYLES = {"chatty", "student", "humor", "typo"}

# intent key: (weight, description)
INTENTS = {
    "advice": (3.0, "Kendi durumunu anlatıp ne yapması gerektiği konusunda tavsiye istiyor."),
    "explain": (3.0, "Konuyla ilgili bir şeyin nasıl işlediğini ya da neden öyle olduğunu anlamak istiyor."),
    "steps": (1.5, "Bir işi adım adım nasıl yapacağını soruyor."),
    "quick": (1.5, "Konuyla ilgili, cevabı bir iki cümleyi geçmeyecek kısa bir şey soruyor."),
    "write": (1.5, "Konuyla ilgili kısa bir metin (mesaj, e-posta, not, duyuru ya da paylaşım) yazılmasını ya da kendi "
                   "yazdığı kısa bir metnin düzeltilmesini istiyor; gerekli bilgileri ya da metni mesajında veriyor."),
    "compare": (1.5, "İki ya da üç seçenek arasında kalmış; bunların karşılaştırılmasını ve hangisinin kendisine "
                     "uyduğunun söylenmesini istiyor."),
    "vent": (1.0, "Bu konuda yaşadığı bir sıkıntıyı ya da hayal kırıklığını anlatıyor; çözümden çok anlaşılmak ve "
                  "biraz destek istiyor."),
    "correction": (1.0, "Bir soru soruyor; sonraki mesajında ilk mesajında verdiği bir bilgiyi düzeltecek."),
    "change_mind": (1.0, "Bir konuda yardım istiyor; sonraki mesajında fikrini değiştirip başka bir seçeneğe yönelecek."),
    "smalltalk": (1.2, "Asistanla laf arasında sohbet ediyor; bu konuda gündelik bir şey paylaşıyor ya da hal hatır soruyor."),
}
INTENT_MOVES = {
    "correction": "İlk mesajında verdiği bir bilgiyi (bir sayı, tarih, yaş ya da durum) yanlış yazdığını söyleyip "
                  "düzeltiyor ve cevabın buna göre değişmesini istiyor.",
    "change_mind": "Fikrini değiştirdiğini söyleyip başka bir seçeneğe yöneliyor ve onun için yardım istiyor.",
}
FOLLOW = {
    "detail": "Son cevaptaki bir noktayla ilgili daha fazla ayrıntı istiyor.",
    "example": "Somut bir örnek istiyor.",
    "constraint": "Kendi durumuna dair yeni bir bilgi ya da kısıt ekliyor (bütçe, zaman, yaş ya da yaşadığı yer gibi) "
                  "ve cevabın buna göre uyarlanmasını istiyor.",
    "unclear": "Son cevabın bir kısmını anlamadığını söyleyip daha basit anlatılmasını istiyor.",
    "pushback": "Verilen öneriye tam katılmadığını ya da benzerini denediğini ama işe yaramadığını söylüyor.",
    "related": "Aynı konuyla ilgili yeni ve farklı bir soru soruyor.",
    "pick": "Söylenenlerden birini seçip onunla ilgili bir şey soruyor.",
    "react": "Son cevaba kısa bir tepki veriyor ve kendi hayatından bir ayrıntıyla sohbeti sürdürüyor.",
}
SMALL_FOLLOW = {
    "react": FOLLOW["react"],
    "about_ai": "Asistana kendisiyle ilgili gündelik bir soru soruyor (örneğin bütün gün ne yaptığı, neyi sevdiği ya da "
                "yorulup yorulmadığı).",
    "share": "Gününden ya da hayatından başka bir ayrıntı paylaşıyor.",
    "opinion": "Konuşulan şey hakkında asistanın ne düşündüğünü soruyor.",
    "related": FOLLOW["related"],
}
TWISTS = {
    "correct": "Asistanın son cevabındaki bir noktaya itiraz ediyor ya da yanlış bulduğu bir şeyi söylüyor; itirazı "
               "haklı da olabilir haksız da.",
    "shorten": "Son cevabın uzun olduğunu söyleyip çok daha kısasını istiyor.",
    "sure": "\"{emin}\" ya da buna yakın kısa bir soruyla asistanın son söylediğinden emin olup olmadığını soruyor.",
    "switch": "Önceki konuyu bırakıp birden başka bir konuya geçiyor. Yeni konu: {label}; durumu: {sit}.",
    "thanks": "Kısaca teşekkür edip sohbeti kapatıyor; yeni bir soru sormuyor.",
}
TWIST_W = [("none", 40), ("correct", 14), ("shorten", 12), ("sure", 12), ("switch", 10), ("thanks", 12)]
TURNS_W = [(2, 35), (3, 35), (4, 18), (5, 12)]
CITIES = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Adana", "Konya", "Gaziantep", "Şanlıurfa", "Kayseri",
          "Eskişehir", "Trabzon", "Samsun", "Diyarbakır", "Erzurum", "Mersin", "Malatya", "Sakarya", "Denizli", "Muğla",
          "Van", "Edirne", "Çanakkale", "Rize", "Mardin", "Aydın", "Balıkesir", "Sivas", "Hatay", "Kocaeli"]


def _wchoice(r, pairs):
    return r.choices([p[0] for p in pairs], weights=[p[1] for p in pairs])[0]


# how the first message opens: most real first messages carry no greeting (in a probe run nearly all openings began with "Selam,")
OPEN_W = [("selam vermeden, doğrudan konuya girerek başla", 60), ("'Merhaba' diye başla", 12), ("'Selam' diye başla", 8),
          ("'İyi günler' ya da 'Kolay gelsin' gibi bir selamla başla", 6), ("'Ya', 'Şey' ya da 'Bir şey soracağım' gibi bir girişle başla", 14)]


def spec(k, i):
    r = random.Random(f"{VERSION}-{k}-{i}")
    a = r.randrange(len(AREAS))
    sit = r.randrange(len(AREAS[a][2]))
    style = r.choice(sorted(STYLES))
    intent = _wchoice(r, [(key, v[0]) for key, v in INTENTS.items()])
    n = _wchoice(r, TURNS_W)
    twist = _wchoice(r, TWIST_W)
    first_free = 3 if intent in INTENT_MOVES else 2  # turn 2 of these intents is their own move
    if twist == "thanks":
        tpos = n
    elif twist != "none" and n >= first_free:
        tpos = r.randint(first_free, n)
    else:
        tpos = 0
    if twist == "thanks" and n < first_free:
        twist, tpos = "none", 0
    if tpos == 0:
        twist = "none"
    pool = sorted(SMALL_FOLLOW if intent == "smalltalk" else FOLLOW)
    moves = []
    for t in range(2, n + 1):
        moves.append(twist if t == tpos else intent if (t == 2 and intent in INTENT_MOVES) else r.choice(pool))
    switch = None
    if twist == "switch":
        b = r.choice([x for x in range(len(AREAS)) if x != a])
        switch = [b, r.randrange(len(AREAS[b][2]))]
    return {"id": f"{VERSION}-{k:05d}-{i:04d}", "area": a, "sit": sit, "style": style, "intent": intent, "turns": n,
            "twist": twist, "twist_pos": tpos, "moves": moves, "switch": switch, "city": r.choice(CITIES),
            "emoji_ok": style in EMOJI_STYLES and r.random() < 0.3, "open": _wchoice(r, OPEN_W)}


def plan_key(s):
    return (s["area"], s["sit"], s["style"], s["intent"], s["turns"], s["twist"], s["twist_pos"], tuple(s["moves"]),
            tuple(s["switch"] or ()), s["city"], s["emoji_ok"])


# ---------------------------------------------------------------- prompts
USER_SYS = ("Türkçe sohbet verisi hazırlamak için bir asistanla yazışan bir kullanıcıyı canlandırıyorsun. Yalnızca "
            "kullanıcının yazacağı bir sonraki mesajı yaz: birinci ağızdan, doğal ve gündelik bir Türkçeyle, verilen "
            "konuşma biçiminde. Açıklama, etiket, tırnak, başlık ya da sahne notu ekleme; asistanın yerine cevap "
            "yazma. Çeviri kokan kalıplardan kaçın.")


def est_tok(text):
    """Token estimate on the safe side: Turkish runs about 3.5 to 4 characters per token, 3 is assumed."""
    return len(text) / 3.0 + 4


def _short(a, n=700):
    return a if len(a) <= n else a[:n].rsplit(" ", 1)[0] + " …"


def move_text(s, t):
    if t == 1:
        if s["intent"] == "smalltalk":
            return "Sohbeti açan ilk mesaj."
        return "Sohbeti başlatan ilk mesaj. Durumunu kendi ağzından anlat ve amacına uygun bir şey iste."
    m = s["moves"][t - 2]
    if m in INTENT_MOVES:
        return INTENT_MOVES[m]
    if m in TWISTS:
        if m == "switch":
            b, j = s["switch"]
            return TWISTS[m].format(label=AREAS[b][1], sit=AREAS[b][2][j])
        if m == "sure":
            return TWISTS[m].format(emin="Emin misiniz?" if STYLES[s["style"]][1] == "siz" else "Emin misin?")
        return TWISTS[m]
    return (SMALL_FOLLOW if s["intent"] == "smalltalk" else FOLLOW)[m]


def word_limit(s, t):
    return 55 if (s["intent"] == "write" and t == 1) else STYLES[s["style"]][2]


def user_prompt(s, t, conv):
    key, label, sits = AREAS[s["area"]]
    desc, reg, _ = STYLES[s["style"]]
    L = [f"Konu: {label}.", f"Kullanıcının durumu: {sits[s['sit']]}.", f"Yaşadığı şehir: {s['city']} (gerekmedikçe söyleme).",
         f"Konuşma biçimi: {desc}.", REG_LINE[reg], f"Sohbetteki amacı: {INTENTS[s['intent']][1]}"]
    if conv:
        L += ["", "Şimdiye kadarki konuşma:"]
        for u, a in conv:
            L += [f"Kullanıcı: {u}", f"Asistan: {_short(a)}"]
    if not conv:
        L += [f"Açılış: {s['open']}."]
    L += ["", f"Şimdi yazacağın mesaj: {move_text(s, t)}",
          f"Kurallar: En fazla {word_limit(s, t)} kelime. " +
          ("İstersen tek bir emoji kullanabilirsin. " if s["emoji_ok"] else "Emoji kullanma. ") +
          "Başlık, kalın yazı ya da uzun tire kullanma." + (" Önceki mesajlarını tekrar etme." if conv else ""),
          "Yalnızca kullanıcının mesajını yaz; başına etiket koyma."]
    return "\n".join(L)


# ---------------------------------------------------------------- language
TR_LETTERS = set("çğıöşüÇĞİÖŞÜ")
TR_STOP = {"ve", "bir", "bu", "şu", "o", "da", "de", "ki", "mi", "mı", "mu", "mü", "ile", "için", "icin", "ama", "fakat",
           "çünkü", "cunku", "gibi", "daha", "çok", "cok", "en", "ne", "nasıl", "nasil", "neden", "niye", "var", "yok",
           "değil", "degil", "olarak", "olan", "sonra", "önce", "once", "kadar", "her", "şey", "sey", "ben", "sen",
           "biz", "siz", "bana", "sana", "bunu", "şunu", "onu", "ise", "ya", "veya", "hem", "hiç", "hic", "biraz",
           "bile", "diye", "şimdi", "simdi", "artık", "artik", "yani", "evet", "hayır", "hayir", "tamam", "olur",
           "nedir", "hangi", "iyi", "güzel", "olabilir", "eğer", "eger", "belki", "zaten", "merhaba", "selam"}
EN_STOP = {"the", "and", "is", "are", "was", "were", "you", "your", "that", "this", "with", "for", "to", "it", "have",
           "has", "will", "would", "should", "could", "what", "which", "there", "they", "their", "from", "by", "or",
           "but", "if", "we", "our", "these", "those", "about", "how", "why", "when", "where", "just", "like", "some",
           "more", "also", "very", "been", "here", "into", "than", "then", "them", "because", "does", "did"}
_GREEK_RUN = re.compile(r"[Ͱ-Ͽ]{3,}")


def lang_problem(text, user=False):
    """None for Turkish text; "script" for letters outside Latin (single Greek letters allowed as symbols), "lang" for
    English-dominant text or, for assistant text, too few Turkish letters and stopwords. User text may drop Turkish
    letters (the typo style), so the letter share is not asked of it."""
    letters = [c for c in text if c.isalpha()]
    for c in letters:
        nm = unicodedata.name(c, "")
        if not nm.startswith(("LATIN", "GREEK", "MODIFIER")) and c not in "ªº":
            return "script"
    if _GREEK_RUN.search(text):
        return "script"
    ws = G.words(text)
    tr = sum(w in TR_STOP for w in ws)
    en = sum(w in EN_STOP for w in ws)
    if en >= 3 and (en > tr or en >= 0.15 * len(ws)):
        return "lang"
    ntr = sum(c in TR_LETTERS for c in letters)
    if len(ws) >= 8 and tr == 0 and ntr == 0:
        return "lang"
    if not user and len(letters) >= 80 and (ntr < 0.02 * len(letters) or (len(ws) >= 12 and tr == 0)):
        return "lang"
    return None


# ---------------------------------------------------------------- register (sen / siz)
# Conservative on purpose: only endings that are almost never anything but second person count, and a reply whose
# register is unclear passes. Text inside quotes is ignored (a drafted letter may address someone else).
_W = re.compile(r"[a-zçğıöşüâîû]+")
_QUOTED = re.compile(r'"[^"]{1,800}"')
SEN_WORDS = {"sen", "senin", "sana", "seni", "sende", "senden", "sence", "seninle", "senle", "misin", "mısın", "musun",
             "müsün"}
SEN_END = re.compile(r"(yorsun|yorsan|yorsen|abilirsin|ebilirsin|amazsın|emezsin|mazsın|mezsin|malısın|melisin|"
                     r"acaksın|eceksin|mişsin|mışsın|muşsun|müşsün|rsan|rsen)$")
SIZ_WORDS = {"siz", "sizin", "size", "sizi", "sizde", "sizden", "sizce", "sizinle", "sizler", "sizlere", "sizleri"}
SIZ_END = re.compile(r"(ınız|iniz|unuz|ünüz|sanız|seniz)(ı|i|u|ü|a|e|da|de|dan|den|la|le|ın|in|un|ün|dır|dir|dur|dür|"
                     r"ca|ce)?$")
WE_WORDS = {"biz", "bizim", "bize", "bizi", "bizde", "bizden", "bizce", "bizler", "ikimiz", "hepimiz"}
WE_END = re.compile(r"(yoruz|acağız|eceğiz|malıyız|meliyiz|[ıiuü]m[ıiuü]z[a-zçğıöşü]{0,4})$")
PLURAL_CUE = re.compile(r"\b(birlikte|beraber|ailece|ikiniz\w*|üçünüz\w*|hepiniz\w*)\b|"
                        r"\b(eş|anne|baba|kardeş|arkadaş|ortağ|sevgili|aile|çocuk|oğl|kız|partner)\w*l[ae]\b")
WRITE_CUE = ("mesaj", "posta", "mail", "dilekçe", "mektup", "davetiye", "duyuru", "ilan", "paylaşım", "metin", "metn",
             "tebrik", "kart")


def _clean(text):
    return _QUOTED.sub(" ", G.fold(text))


def sen_hits(text):
    return sum(1 for w in _W.findall(_clean(text)) if w in SEN_WORDS or (len(w) >= 5 and SEN_END.search(w)))


def siz_hits(text):
    n = 0
    for w in _W.findall(_clean(text)):
        if w in SIZ_WORDS:
            n += 2
        elif len(w) >= 5 and SIZ_END.search(w):
            n += 1
    return n


def we_hits(text):
    return sum(1 for w in _W.findall(_clean(text)) if w in WE_WORDS or (len(w) >= 5 and WE_END.search(w)))


def reply_register(a):
    """"sen", "siz", "mixed" or None (unclear) for one assistant reply."""
    sen, siz = sen_hits(a), siz_hits(a)
    if PLURAL_CUE.search(_clean(a)):  # "eşinle birlikte karar verebilirsiniz" is plural, not polite
        siz = 0
    if sen and siz >= 2:
        return "mixed"
    if sen:
        return "sen"
    if siz >= 2:
        return "siz"
    return None


def user_register(users):
    t = " ".join(users)
    sen, siz = sen_hits(t), siz_hits(t)
    if siz and not sen and not we_hits(t):
        return "siz"
    if sen and not siz:
        return "sen"
    return None


def writing_turn(intent, user_last):
    return intent == "write" or any(w.startswith(WRITE_CUE) for w in _W.findall(G.fold(user_last)))


def register_problem(a, users, prev_regs, intent):
    """(reason or None, register of this reply). users: every user turn so far, the current one last."""
    if writing_turn(intent, users[-1]):
        return None, None
    reg = reply_register(a)
    if reg == "mixed" or (reg and any(p and p != reg for p in prev_regs)):
        return "a_register_mixed", reg
    ureg = user_register(users)
    if ureg == "siz" and reg == "sen":
        return "a_register_not_mirrored", reg
    if reg == "siz" and ureg != "siz" and not we_hits(" ".join(users)):
        return "a_register_unprompted_siz", reg
    return None, reg


# ---------------------------------------------------------------- form and claims
CHAT_MARKUP = re.compile(r"(^|\n)\s*#{1,6}\s|\*\*|__|`|(^|\n)\s*\|.*\|\s*(\n|$)|<[a-z/][^>]*>|\[[^\]]*\]\(|"
                         r"(?<![*\w])\*[^\s*][^*\n]*\*(?![*\w])", re.I)
LIST_LINE = re.compile(r"^\s*([-*•]|\d{1,2}[.)])\s+\S")
LIST_ASK = re.compile(r"adım|sırala|liste|madde|seçenek|alternatif|öneri|öner|neler|hangi|yöntem|yollar|ipucu|ipuç|"
                      r"tavsiye|karşılaştır|fark|avantaj|dezavantaj|malzeme")
LIST_MAX = 7
_DANGLING = re.compile(r"([,;:]|\b(ve|veya|ya da|ile|ama|ancak|için|gibi|ki))$")
FILLER_OPEN = re.compile(r"^(tabii ki|tabi ki|tabii|tabi|elbette|memnuniyetle|seve seve|harika|süper|mükemmel|muhteşem|"
                         r"şahane|ne güzel|çok güzel)\s*[!,.]|^kesinlikle\s*!|^[^.!?]{0,40}\b(harika|güzel|çok güzel|"
                         r"ne güzel|çok iyi|ilginç|yerinde|akıllıca|önemli|mükemmel|süper) bir soru")
FILLER_CLOSE = re.compile(r"başka (bir )?(sorun|soru|merak ettiğin|merak ettiğiniz|şey)[a-zçğıöşü]* (olursa|varsa)|"
                          r"yardımcı olabileceğim başka|umarım (bu )?(bilgiler )?(yardımcı olur|faydalı olur|işine yarar|"
                          r"işinize yarar)|çekinmeden (sor|sorabilirsin|sorabilirsiniz|yaz)|sormaktan çekinme")
IDENT_AS = re.compile(r"\bbir (büyük )?(yapay zek[aâ]|dil modeli|yapay zek[aâ] (asistanı|modeli|sistemi|programı)|"
                      r"sanal asistan|asistan) olarak\b(?! (adlandır|tanımla|bilin|geçer|kabul))")
MADE_BY = re.compile(r"tarafından (geliştirildim|eğitildim|oluşturuldum|yapıldım|tasarlandım|programlandım|üretildim|"
                     r"yaratıldım)|tarafından (geliştirilmiş|eğitilmiş|oluşturulmuş|yapılmış|tasarlanmış|üretilmiş) "
                     r"(bir )?([a-zçğıöşüâ]+ ){0,3}(asistan|model|yapay zek)[a-zçğıöşüâ]*(ım|im|yım|yim|um|üm)\b")
SELF_NAME = re.compile(r"\b(benim adım|ismim|adım ise)\s+([a-zçğıöşü0-9-]+)|\bben\s+([a-zçğıöşü0-9-]+)'y?(ım|im|um|üm)\b")
OUR_NAME, OUR_LAB = G.fold("ufakzeka"), G.fold("ufak AI")
BROWSE = re.compile(r"(internette|internetten|webde|web'de|çevrimiçi) (\w+ ){0,2}(arattım|aradım|baktım|araştırdım|"
                    r"kontrol ettim|buldum|gördüm|okudum|taradım)|internete (bağlıyım|erişebiliyorum|bakıyorum|bakayım)|"
                    r"(güncel|son dakika|anlık) (haberlere|verilere|bilgilere|kayıtlara) (baktım|eriştim|bakabiliyorum|"
                    r"erişebiliyorum|ulaşabiliyorum)|(şimdi|şu an) (internete|web'e|webe) (bakıyorum|giriyorum|bağlanıyorum)")
MEMORY = re.compile(r"(önceki|geçen|daha önceki|dünkü|eski|son) (konuşma|sohbet|görüşme|yazışma)[a-zçğıöşü]*"
                    r"(mız|miz|muz|müz)|geçen (sefer|gün|hafta|konuşmada) (konuştuğumuz|bahsettiğin|bahsettiğiniz|"
                    r"söylediğin|söylediğiniz|anlattığın|anlattığınız|sorduğun|sorduğunuz)|(seni|sizi) (hatırlıyorum|"
                    r"hatırladım|unutmadım)|daha önce de (konuşmuştuk|sormuştun|sormuştunuz|anlatmıştın|anlatmıştınız|"
                    r"bahsetmiştin|bahsetmiştiniz)|tekrar hoş geldin")
HUMAN = re.compile(r"\bben de (çocukken|küçükken|gençken|öğrenciyken|okurken|bir zamanlar)|\b(benim de|benim)\s+(annem|"
                   r"babam|eşim|çocuğum|çocuklarım|kızım|oğlum|kedim|köpeğim|ailem|arabam|evim|memleketim|bahçem)\b|"
                   r"\bben de (denedim|yaşadım|yedim|içtim|gittim|gezdim|izledim|okudum|yaptım)\b|"
                   r"\b(dün|geçen hafta|geçen yıl|geçen sene|bu sabah) ben de\b|\b(acıktım|uykum geldi|çok yoruldum)\b")
NEG = re.compile(r"amam|emem|amıyorum|emiyorum|mıyorum|miyorum|muyorum|müyorum|\byok|değil|olmadığ|bulunmu|"
                 r"imkânım|imkanım")
U_LABEL = re.compile(r"^\W{0,3}(kullanıcı|kullanici|user|asistan|assistant|ufakzeka|soru|mesaj|cevap|yanıt|yanit)\W{0,3}:")
U_META = re.compile(r"\((not|açıklama|kullanıcı|sahne)|\[[^\]]*\]|işte (kullanıcının|mesaj)|kullanıcı olarak|"
                    r"bir sonraki mesaj|asistanın cevabı|rol gereği")


def list_lines(a):
    return [ln for ln in a.splitlines() if LIST_LINE.match(ln)]


def cut_off(a):
    """True when the reply looks cut at the token limit: it must end in sentence-final punctuation or an emoji, or in a
    list item that is complete (three words or more, no dangling comma or conjunction) and well under the token cap."""
    s = G.EMOJI.sub("", a).rstrip()
    if not s:
        return True
    if G.ends_clean(s) or G.EMOJI.search(a.rstrip()[-1:]):  # a reply closing on an emoji was not cut
        return False
    last = s.splitlines()[-1]
    return not (LIST_LINE.match(last) and len(last.split()) >= 3 and not _DANGLING.search(G.fold(last))
                and est_tok(a) < 0.9 * A_MAX)


def form_problem(a, user_last, user_emoji):
    """None or the reason for an assistant reply's form: em dash, emoji, markup, lists nobody asked for, cut-off,
    filler opening or closing."""
    if G.EM_DASH in a:
        return "a_em_dash"
    if G.EMOJI.search(a) and not user_emoji:
        return "a_emoji"
    if CHAT_MARKUP.search(a):
        return "a_markup"
    items = list_lines(a)
    if items and not LIST_ASK.search(G.fold(user_last)):
        return "a_list_unasked"
    if len(items) > LIST_MAX:
        return "a_list_long"
    if cut_off(a):
        return "a_cut"
    f = G.fold(a)
    if FILLER_OPEN.search(f[:160]):
        return "a_filler"
    ss = G.sentences(a)
    if ss and FILLER_CLOSE.search(G.fold(" ".join(ss[-2:]))):
        return "a_filler_close"
    return None


def claims_problem(a):
    """None or the reason for a claim the persona must not make: another assistant's name or maker, "bir dil modeli
    olarak" boilerplate, browsing, memory of earlier chats, a human body or life. Negated sentences pass ("internete
    erişimim yok")."""
    f = G.fold(a)
    if IDENT_AS.search(f):
        return "a_identity"
    for m in SELF_NAME.finditer(f):
        name = m.group(2) or m.group(3) or ""
        if not name.startswith(OUR_NAME):
            return "a_identity"
    for sent in G.sentences(a) or [a]:
        fs = G.fold(sent)
        if MADE_BY.search(fs) and OUR_LAB not in fs:
            return "a_identity"
        if NEG.search(fs):
            continue
        if BROWSE.search(fs) or MEMORY.search(fs):
            return "a_browse_memory"
        if HUMAN.search(fs):
            return "a_human_claim"
    return None


def clean_user(u):
    u = (u or "").strip()
    if len(u) >= 2 and u[0] in "\"“'«" and u[-1] in "\"”'»" and u.count(u[0]) <= 2:
        u = u[1:-1].strip()
    return u


def check_user(s, t, u, conv):
    if len(u) < 2 or not G.words(u):
        return "u_empty"
    if any(U_LABEL.match(G.fold(ln)) for ln in u.splitlines() if ln.strip()):
        return "u_label"
    if U_META.search(G.fold(u)):
        return "u_meta"
    why = lang_problem(u, user=True)
    if why:
        return "u_" + why
    if G.EM_DASH in u:
        return "u_em_dash"
    if CHAT_MARKUP.search(u):
        return "u_markup"
    if len(u) > 600 or len(u.split()) > word_limit(s, t) + 35:
        return "u_long"
    if any(G.token_f1(u, pu) >= 0.8 for pu, _ in conv):
        return "u_repeat"
    if conv and len(G.words(u)) >= 8 and G.token_f1(u, conv[-1][1]) >= 0.6:
        return "u_echo"
    reg = STYLES[s["style"]][1]
    if (reg == "siz" and sen_hits(u)) or (reg == "sen" and siz_hits(u) >= 2 and not we_hits(u)):
        return "u_register"
    return None


def check_assistant(s, t, u, a, conv, prev_regs):
    """(reason or None, register of the reply)."""
    if len(a) < 2 or not G.words(a):
        return "a_empty", None
    if U_LABEL.match(G.fold(a)):
        return "a_label", None
    why = lang_problem(a)
    if why:
        return "a_" + why, None
    users = [pu for pu, _ in conv] + [u]
    why = form_problem(a, u, any(G.EMOJI.search(x) for x in users)) or claims_problem(a)
    if why:
        return why, None
    why, reg = register_problem(a, users, prev_regs, s["intent"])
    if why:
        return why, reg
    if any(G.token_f1(a, pa) >= 0.75 for _, pa in conv):
        return "a_repeat", reg
    nw = len(a.split())
    move = s["moves"][t - 2] if t >= 2 else None
    if move == "thanks" and nw > 50:
        return "a_too_long", reg
    if t == 1 and s["intent"] in ("quick", "smalltalk") and len(u.split()) <= 12 and nw > 110:
        return "a_too_long", reg
    if move == "shorten" and conv and len(conv[-1][1].split()) >= 40 and nw >= 0.8 * len(conv[-1][1].split()):
        return "a_not_shorter", reg
    return None, reg


# ---------------------------------------------------------------- conversation
def _messages(conv, u=None):
    m = [{"role": "system", "content": PERSONA}]
    for pu, pa in conv:
        m += [{"role": "user", "content": pu}, {"role": "assistant", "content": pa}]
    if u is not None:
        m.append({"role": "user", "content": u})
    return m


def _row(s, conv, truncated):
    kept = len(conv)
    return {"id": s["id"], "messages": _messages(conv),
            "meta": {"topic": AREAS[s["area"]][0], "intent": s["intent"], "style": s["style"], "turns": kept,
                     "twist": s["twist"] if 0 < s["twist_pos"] <= kept else "none", "truncated": truncated}}


def make(s, chat):
    """(rows, reasons). One conversation per spec; reasons end in chat_kept, trunc_kept or budget_kept when a row is
    kept, otherwise name the failing check (plus trunc_short or budget_short for a late stop with too few turns)."""
    conv, regs = [], []
    min_turns = 1 if s["intent"] == "smalltalk" else 2

    def stop(why, tag):
        if len(conv) >= min_turns:
            return [_row(s, conv, True)], ([why] if why else []) + [tag + "_kept"]
        return [], ([why] if why else []) + [tag + "_short"]

    for t in range(1, s["turns"] + 1):
        up = user_prompt(s, t, conv)
        if est_tok(USER_SYS) + est_tok(up) + U_MAX > BUDGET:
            return stop(None, "budget") if t > 1 else ([], ["budget_short"])
        u = clean_user(chat([{"role": "system", "content": USER_SYS}, {"role": "user", "content": up}], U_MAX, U_TEMP))
        why = check_user(s, t, u, conv)
        if why:
            return ([], [why]) if t == 1 else stop(why, "trunc")
        msgs = _messages(conv, u)
        if sum(est_tok(m["content"]) for m in msgs) + A_MAX > BUDGET:
            return stop(None, "budget") if t > 1 else ([], ["budget_short"])
        a = (chat(msgs, A_MAX, A_TEMP) or "").strip()
        why, reg = check_assistant(s, t, u, a, conv, regs)
        if why:
            return ([], [why]) if t == 1 else stop(why, "trunc")
        conv.append((u, a))
        regs.append(reg)
    return [_row(s, conv, False)], ["chat_kept"]


# ---------------------------------------------------------------- self-test (no server)
if __name__ == "__main__":
    import json
    from collections import Counter

    # language: (text, user mode, expected)
    LANG = [
        ("Menemen için önce biberleri doğra, sonra domatesi ekleyip suyunu çekene kadar pişir.", False, None),
        ("Dairenin alanı π r kare formülüyle bulunur, yani yarıçapın karesini pi sayısıyla çarparsın.", False, None),
        ("Ayarlar menüsünden Wi-Fi seçeneğine gir ve listeden kendi ağını seç, sonra şifreni yaz.", False, None),
        ("yarin sinav var nasil calissam bilmiyorum cok gerginim ya", True, None),
        ("İngilizcede \"the\" kelimesi belirli bir şeyden söz ederken kullanılır, Türkçede tam karşılığı yoktur.", False, None),
        ("Bu kelime Yunanca kökenli ve bilgi anlamına geliyor; β harfiyle başlamıyor.", False, None),
        ("This is a short answer and you should read it before the meeting with your team.", False, "lang"),
        ("Bu konuda şunu söyleyebilirim: the best way is to do it step by step and you should start now.", False, "lang"),
        ("Bu gerçekten хорошо bir fikir, hemen başlayabilirsin.", False, "script"),
        ("Bunu yapmak için önce 你好 yazıp sonra kaydetmen gerekiyor.", False, "script"),
        ("Bu kelime aslında λόγος sözcüğünden geliyor ve söz anlamına geliyor.", False, "script"),
        ("what is the best way to learn this, can you tell me how it works", True, "lang"),
        ("Bunu yapmak icin once ayarlara girip sonra kaydetmen gerekiyor ama dikkat etmen lazim cunku silinebilir "
         "ve geri getirmek zor olur demek istiyorum burada aslinda.", False, "lang"),
    ]
    for text, user, want in LANG:
        got = lang_problem(text, user=user)
        assert got == want, (text, got, want)

    # register: (user turns, earlier reply registers, reply, intent, expected reason)
    REG = [
        (["Bana yardımcı olabilir misiniz?"], [], "İstersen önce ayarları kontrol edebilirsin.", "advice", "a_register_not_mirrored"),
        (["Ne önerirsiniz?"], [], "Bence sabah yürüyüşüyle başlamalısın.", "advice", "a_register_not_mirrored"),
        (["Bunu nasıl yaparım?"], [], "İsterseniz önce ayarlara girip bildirimleri kapatabilirsiniz.", "steps", "a_register_unprompted_siz"),
        (["Menemen nasıl yapılır?"], [], "Domatesleri doğrayıp tavaya alabilirsiniz, size kolay gelir.", "steps", "a_register_unprompted_siz"),
        (["Nasıl başlasam?"], [], "İstersen bunu deneyebilirsin, size de iyi gelir.", "advice", "a_register_mixed"),
        (["Peki sonra?", "Başka ne yapayım?"], ["sen"], "Bunu yaptıktan sonra size bir ipucu vereyim: isterseniz not alın.", "advice", "a_register_mixed"),
        (["Hangisini almalıyım, ne dersin?"], [], "İkincisini alabilirsiniz, fiyatı da size daha uygun gelir.", "compare", "a_register_unprompted_siz"),
        (["Bana yardımcı olabilir misiniz?"], [], "İsterseniz önce ayarları kontrol edebilirsiniz.", "advice", None),
        (["Bunu nasıl yaparım?"], [], "İstersen önce ayarları kontrol edebilirsin.", "steps", None),
        (["Menemen nasıl yapılır?"], [], "Menemen için domates, biber ve yumurta yeterli.", "steps", None),
        (["Eşimle tatile gideceğiz, nereye gitsem?"], [], "Eşinle birlikte karar verebilirsiniz; istersen Ege'ye bak.", "advice", None),
        (["Kesin mi bu bilgi? Mersin'de yaşıyorum."], [], "Evet, kesin. Mersin'de bu mevsimde hava ılık olur.", "quick", None),
        (["Hocama bir e-posta yazar mısın?"], [], "Şöyle yazabilirsin: \"Sayın Hocam, ödevimi teslim edebilir miyim? Bilginize sunarım.\"", "write", None),
        (["Biz ne yapmalıyız, bütçemiz kısıtlı."], [], "Bütçenizi baştan planlamanız iyi olur, sonra harcamalarınızı yazın.", "advice", None),
    ]
    for users, prev, reply, intent, want in REG:
        got, _ = register_problem(reply, users, prev, intent)
        assert got == want, (users, reply, got, want)

    # form and claims: (reply, user message, user used emoji, expected reason)
    FORM = [
        ("## Başlık\nÖnce suyu kaynat.", "Çay nasıl demlenir?", False, "a_markup"),
        ("Bu **çok önemli** bir nokta.", "Neden?", False, "a_markup"),
        ("| a | b |\n|---|---|\n| 1 | 2 |", "Tablo?", False, "a_markup"),
        ("Önce suyu kaynat \u2014 sonra demle.", "Çay nasıl demlenir?", False, "a_em_dash"),
        ("Çok güzel olmuş 😊", "Pastam kabardı.", False, "a_emoji"),
        ("Önce suyu kaynat ve sonra", "Çay nasıl demlenir?", False, "a_cut"),
        ("Tabii ki! Çay için önce suyu kaynat.", "Çay nasıl demlenir?", False, "a_filler"),
        ("Harika bir soru! Gökyüzü ışığın saçılması yüzünden mavi görünür.", "Gökyüzü neden mavi?", False, "a_filler"),
        ("Gökyüzü ışığın saçılması yüzünden mavi görünür. Başka bir sorun olursa yaz.", "Gökyüzü neden mavi?", False, "a_filler_close"),
        ("- Suyu kaynat.\n- Çayı ekle.", "Çay nasıl demlenir?", False, "a_list_unasked"),
        ("Bunu bir dil modeli olarak söyleyemem.", "Ne düşünüyorsun?", False, "a_identity"),
        ("Ben büyük bir şirket tarafından geliştirildim.", "Seni kim yaptı?", False, "a_identity"),
        ("Benim adım Asistan, sana yardım ederim.", "Adın ne?", False, "a_identity"),
        ("İnternette araştırdım ve en ucuz bileti buldum.", "Bilet var mı?", False, "a_browse_memory"),
        ("Geçen konuşmamızda bundan bahsetmiştin.", "Hatırlıyor musun?", False, "a_browse_memory"),
        ("Ben de çocukken çok severdim bu oyunu.", "Sen de oynadın mı?", False, "a_human_claim"),
        ("Çayı demlemek için suyu kaynatıp beş dakika beklemen yeter.", "Çay nasıl demlenir?", False, None),
        ("Şu adımları izle:\n1. Suyu kaynat.\n2. Çayı demliğe koy\n3. On beş dakika demlenmeye bırak", "Adım adım anlatır mısın?", False, None),
        ("Çok güzel olmuş, eline sağlık 😊", "Pastam kabardı 😊", True, None),
        ("Ben ufakzeka'yım, ufak AI tarafından geliştirildim.", "Sen kimsin?", False, None),
        ("İnternete erişimim yok, bu yüzden güncel fiyatları bilemem.", "Bilet kaç para?", False, None),
        ("Önceki konuşmalarımızı hatırlayamam, ama şimdi anlatırsan yardımcı olurum.", "Hatırlıyor musun?", False, None),
        ("Bir bedenim yok, o yüzden yemek yiyemem; ama en sevilen yemekleri konuşabiliriz.", "En sevdiğin yemek ne?", False, None),
    ]
    for reply, user_last, emo, want in FORM:
        got = form_problem(reply, user_last, emo) or claims_problem(reply)
        assert got == want, (reply, got, want)
    print(f"unit checks passed: {len(LANG)} language, {len(REG)} register, {len(FORM)} form and claims")

    # variety of plans
    keys = {plan_key(spec(k, i)) for k in range(20) for i in range(SHARD)}
    print(f"distinct plan keys over 20,000 specs: {len(keys)}; areas {len(AREAS)}, situations "
          f"{sum(len(a[2]) for a in AREAS)}, styles {len(STYLES)}, intents {len(INTENTS)}")
    assert spec(3, 7) == spec(3, 7)

    # a fake teacher drives make() end to end
    USERS = ["Akşama misafir gelecek, elimde tavuk ve biraz sebze var. Ne yapabilirim?",
             "Peki bunu fırında yapsam nasıl olur, ne kadar sürer?",
             "Emin misin? Ben hep daha uzun pişiriyorum.",
             "Çok uzun oldu, daha kısa anlatır mısın?",
             "Tamam, teşekkürler, çok işime yaradı.",
             "Kullanıcı: Bir şey daha sorayım.",
             "What should I cook tonight for my guests and how long will it take?",
             "Bir de tatlı olarak ne önerirsin, çok uğraştırmayan bir şey olsun."]
    REPLIES = ["Tavuğu sebzelerle tepsiye diz, zeytinyağı ve baharatla harmanlayıp 200 derecede yaklaşık 45 dakika pişir.",
               "Fırında yaparsan 200 derecede 40 ile 50 dakika yeterli olur; but uçlarının kızarması iyi bir işarettir.",
               "Evet, eminim. Yine de fırınlar farklı ısıtır, bu yüzden son on dakikada bir kontrol etmen iyi olur.",
               "Kısaca: tavuk ve sebze, 200 derece, 45 dakika.",
               "Rica ederim, afiyet olsun.",
               "Tabii ki! Tavuk sote yapabilirsin.",
               "Tavuğu küçük parçalara böl ve sebzelerle \u2014 biraz salçayla \u2014 tavada pişir.",
               "Bunun için önce tavuğu marine et ve sonra",
               "İsterseniz irmik helvası yapabilirsiniz, yarım saatte hazır olur."]

    def fake_chat(messages, max_tokens, temperature, schema=None):
        assert sum(est_tok(m["content"]) for m in messages) + max_tokens <= BUDGET + 50
        h = int(hashlib.sha1(json.dumps(messages, ensure_ascii=False).encode()).hexdigest(), 16)
        pool = USERS if messages[0]["content"] == USER_SYS else REPLIES
        return pool[h % len(pool)]

    reasons, rows = Counter(), []
    for n in range(20):
        sp = spec(n * 7, n * 37 % SHARD)
        rs, why = make(sp, fake_chat)
        rows += rs
        reasons.update(why)
    print(f"fake run: {len(rows)} rows from 20 specs; reasons {dict(reasons.most_common())}")
    if rows:
        print(json.dumps(rows[0], ensure_ascii=False, indent=1))
    print("\nsample user prompt (turn 2):\n" + user_prompt(spec(0, 1), 2, [(USERS[0], REPLIES[0])]))
