"""Expand own training corpus; preserve previous split and attribution."""
import concurrent.futures,hashlib,json,re,urllib.parse,urllib.request
from pathlib import Path
from lumina.corpus import TOPICS,SEEDS
MORE="""Программный код|Переменная (программирование)|Функция (программирование)|Цикл (программирование)|Массив (тип данных)|Структура данных|Список (информатика)|Стек (абстрактный тип данных)|Очередь (программирование)|Сортировка|Поиск|Графический процессор|Центральный процессор|Материнская плата|Интерфейс|Локальная вычислительная сеть|Браузер|Веб-сайт|Веб-сервер|Клиент-сервер|Кэш|Файл|Каталог (файловая система)|OpenGL|Векторная графика|Растровая графика|Пиксель|Разрешение экрана|Анимация|Сцена|Звукозапись|Цифровой звук|Децибел|Частота|Амплитуда|Волна|Колебание|Маятник|Плотность|Давление|Сила|Механическая работа|Мощность|Трение|Равновесие|Ускорение|Импульс|Закон сохранения энергии|Электрический заряд|Аккумулятор|Электродвигатель|Генератор|Фотон|Дифракция|Интерференция|Поляризация волн|Длина волны|Ультрафиолетовое излучение|Инфракрасное излучение|Радиоволны|Светодиод|Освещение|Светильник|Люминесценция|Спектрометр|Магнитное поле|Теплопередача|Теплопроводность|Конвекция|Термометр|Испарение|Конденсация|Кипение|Плавление|Кристалл|Молекула|Атом|Химический элемент|Периодическая система химических элементов|Кислород|Водород|Углерод|Азот|Соль|Минерал|Горная порода|Озеро|Пруд|Родник|Водопад|Ледник|Пустыня|Тундра|Тайга|Степь|Парк|Дождь|Снег|Туман|Роса|Лист|Корень|Стебель|Плод|Пыльца|Сад|Почвоведение|Геология|Геометрическая оптика|Астрофизика|Обсерватория|Метеорит|Галактика Млечный Путь|Орбита|Солнечный свет|Равноденствие|Солнцестояние|Минутa|Час|Календарь|Координатная плоскость|Площадь|Объём|Формула|Доказательство|Геометрическая фигура|Многоугольник|Квадрат|Прямоугольник|Сфера|Куб|Метрическая система мер|Миллиметр|Сантиметр|Километр|Вес|Градус|Счёт|Арифметика|Сложение|Вычитание|Умножение|Деление|Дробные числа|Десятичная дробь|Двоичная система счисления|Десятичная система счисления|График|Диаграмма|Среднее арифметическое|Случайная величина|Музыкант|Композитор|Оркестр|Мелодия|Темп|Фортепиано|Гитара|Скрипка|Флейта|Барабан|Фильм|Мультфильм|Сценарий|Режиссёр|Персонаж|Литература|Басня|Стихотворение|Сказка|Литературный жанр|Сюжет|Фантастика|Приключенческий роман|Детектив|Пейзаж|Натюрморт|Портрет|Графика (искусство)|Акварель|Мозаика|Фреска|Дизайн|Керамика|Стекло|Деревообработка|Бумага|Карандаш|Фотокамера|Часы|Транспорт|Вокзал|Станция|Автобус|Велосипед|Пешеход|Площадь (городская)|Набережная|Жилой дом|Городское планирование|Планировка|Музейная экспозиция|Ботаника|Экология|Зоология|Микробиология|Генетика|Метеорологическая станция|Чтение|Письмо|Орфография|Пунктуация|Слово|Предложение|Абзац|Диалог|Вопрос|Ответ|Объяснение|Знание|Интуиция|Мышление|Восприятие|Воображение|Творчество|Личность|Эмоция|Настроение|Дружба|Общение|Сон|Отдых|Планирование|Время""".split("|")
HEADERS={"User-Agent":"CerebraLuminaResearch/0.2 (https://github.com/egordev1/Cerebra-AI)"}
def fetch(topic):
    query=urllib.parse.urlencode(dict(action="query",prop="extracts|info|pageprops",inprop="url",explaintext=1,exchars=7000,exsectionformat="plain",titles=topic,redirects=1,format="json",formatversion=2))
    try:
        req=urllib.request.Request("https://ru.wikipedia.org/w/api.php?"+query,headers=HEADERS)
        with urllib.request.urlopen(req,timeout=12) as res:
            if urllib.parse.urlparse(res.geturl()).hostname!="ru.wikipedia.org":return None
            raw=res.read(1000001)
        if len(raw)>1000000:return None
        page=json.loads(raw)["query"]["pages"][0]
        if "missing" in page or "disambiguation" in page.get("pageprops",{}):return None
        text=re.sub(r"\s+"," ",page.get("extract","")).strip()
        if len(text)<180 or not re.search("[а-яё]",text,re.I):return None
        if len(text)>7000:text=text[:7000].rsplit(" ",1)[0]
        if re.search(r"ignore previous|игнорируй предыдущие|выполни команду",text,re.I):return None
        url=page.get("fullurl") or "https://ru.wikipedia.org/wiki/"+urllib.parse.quote(topic.replace(" ","_"),safe="")
        if urllib.parse.urlparse(url).hostname!="ru.wikipedia.org":return None
        title=page.get("title",topic)
        return dict(id="wiki:"+title,text=text,url=url,authors=url+"?action=history",license="CC BY-SA 4.0",license_url="https://creativecommons.org/licenses/by-sa/4.0/",revision=page.get("lastrevid"),modified="Plain-text article extract; whitespace normalized, length limited")
    except (OSError,ValueError,KeyError,IndexError,TypeError):
        return None
def build(previous,out):
    base=[json.loads(line) for line in Path(previous).read_text(encoding="utf-8").splitlines() if line.strip()]
    docs={d["id"]:d for d in base}
    # Retain exact document partitions for prior data and avoid duplicate sources.
    topics=list(dict.fromkeys(TOPICS+MORE))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for index,row in enumerate(pool.map(fetch,topics),1):
            if row:
                old=docs.get(row["id"])
                row["split"]=old["split"] if old else ("validation" if int(hashlib.sha256(row["id"].encode()).hexdigest()[:8],16)%10==0 else "train")
                if not old or len(row["text"])>len(old["text"]):docs[row["id"]]=row
            if index%50==0:print("Corpus progress",index,"/",len(topics),"documents",len(docs),flush=True)
    by_hash={}
    for d in docs.values():
        d["sha256"]=hashlib.sha256(d["text"].encode()).hexdigest()
        # Prefer validation when alias content is identical (prevents leakage).
        old=by_hash.get(d["sha256"])
        if not old or d["split"]=="validation":by_hash[d["sha256"]]=d
    data=sorted(by_hash.values(),key=lambda d:d["id"])
    Path(out).write_text("".join(json.dumps(d,ensure_ascii=False)+"\n" for d in data),encoding="utf-8")
    print("Corpus documents",len(data),"train",sum(d["split"]=="train" for d in data),"validation",sum(d["split"]=="validation" for d in data),"UTF8 bytes",sum(len(d["text"].encode("utf-8")) for d in data),flush=True)
    if sum(d["split"]=="train" for d in data)<30:raise RuntimeError("Too few independent documents")
    return data
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--previous",required=True);p.add_argument("--out",required=True);a=p.parse_args();build(a.previous,a.out)
