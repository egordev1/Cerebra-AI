# Календарь обучения Cerebra AI

![Годовой календарь обучения](calendar.svg)

[**Открыть интерактивный календарь (GitHub Pages)**](https://egordev1.github.io/Cerebra-AI/training-calendar/)

**Обновлено: 23.12.2026 06:45 МСК (UTC+3).**

Подтверждено **31 успешных запусков**, **123 162** измеренных обновлений весов. Чистое время оптимизатора Lumina/Lexia — **368,6 мин**; Uria отдельно — **268,6 мин** измеренного цикла обучения.

Это календарь **реального обучения**, а не GitHub commits. При переходе через полночь весь запуск отнесён к дате итогового отчёта: точное распределение времени по дням не измерено. Серый день означает отсутствие проверенного отчёта в этом реестре, не отсутствие обучения. Исторический реестр неполный. Неизмеренные минуты или шаги показаны как «—». Активные/неуспешные запуски не включаются в суммы.

## Итог по моделям

| Модель | Завершено | Оптимизатор, мин | Цикл обучения, мин | Подтверждённые шаги |
|---|---:|---:|---:|---:|
| Lumina | 10 | 208,5 | — | 72 310 |
| Uria | 13 | — | 268,6 | 28 900 |
| Lexia | 8 | 160,0 | — | 21 952 |

## Дни и отчёты

Тесты разных версий могут иметь разные наборы и знаменатели. Успешный CI не означает допуск к серверу. Ссылка версии ведёт в оригинальный Actions, ссылки архива/PNG — к исходным публичным артефактам (GitHub может потребовать вход; они ограничены сроком хранения).

### 23.12.2026 — завершено (МСК)

| Модель | Запуски | Оптимизатор, мин | Цикл, мин | Шаги |
|---|---:|---:|---:|---:|
| Lumina | 7 | 160,0 | — | 51 908 |
| Uria | 9 | — | 201,7 | 22 200 |
| Lexia | 8 | 160,0 | — | 21 952 |

| Модель / версия | Мин.¹ | Шаги | Проверенный тест | Статус версии | Отчёт и файлы |
|---|---:|---:|---|---|---|
| Lumina [20M](https://github.com/egordev1/Cerebra-AI/actions/runs/51165596166) | 20,0 оптим. | 4 830 | Свободный диалог V9: 4/10; старые тесты хуже | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51165596166/job/158021906966) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51165596166/artifacts/17594841480) |
| Lumina [V9](https://github.com/egordev1/Cerebra-AI/actions/runs/51173400367) | 20,0 оптим. | 7 402 | Свободный диалог V9: 1/10 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51173400367/job/158048853747) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51173400367/artifacts/17598081747) |
| Lumina [V10](https://github.com/egordev1/Cerebra-AI/actions/runs/51180448734) | 20,0 оптим. | 7 842 | Свободный диалог V9: 1/10 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51180448734/job/158073302803) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51180448734/artifacts/17600996363) |
| Lumina [V11](https://github.com/egordev1/Cerebra-AI/actions/runs/51188253355) | 25,0 оптим. | 8 852 | Свободный диалог V9: 2/10 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51188253355/job/158100330433) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51188253355/artifacts/17605505522) |
| Lumina [V12](https://github.com/egordev1/Cerebra-AI/actions/runs/51196649362) | 25,0 оптим. | 10 320 | Свободный диалог V9: 1/10; операции 33/200 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51196649362/job/158128988322) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51196649362/artifacts/17608476564) |
| Lumina [V13](https://github.com/egordev1/Cerebra-AI/actions/runs/51206989777) | 25,0 оптим. | 4 237 | Свободный диалог V9: 1/10; операции 35/200 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51206989777/job/158163870138) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51206989777/artifacts/17613862906) |
| Lumina [V14](https://github.com/egordev1/Cerebra-AI/actions/runs/51217134004) | 25,0 оптим. | 8 425 | Свободный диалог V9: 1/10; операции 45/200; контекст 35/72 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51217134004/job/158197798760) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51217134004/artifacts/17616429420) |
| Uria [V5](https://github.com/egordev1/Cerebra-AI/actions/runs/51165051599) | 14,9 цикл | 2 400 | Фигуры: 9/16; объекты 16/30 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51165051599/job/158020015385) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51165051599/artifacts/17593557205) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51165051599/artifacts/17593287593) |
| Uria [V6](https://github.com/egordev1/Cerebra-AI/actions/runs/51170541046) | 21,6 цикл | 2 800 | Фигуры: 11/16; объекты 25/30 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51170541046/job/158038935374) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51170541046/artifacts/17595269144) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51170541046/artifacts/17594919575) |
| Uria [V7](https://github.com/egordev1/Cerebra-AI/actions/runs/51177960779) | 31,6 цикл | 3 000 | Фигуры: 13/16; объекты 25/30 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51177960779/job/158064643428) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51177960779/artifacts/17600413615) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51177960779/artifacts/17600214128) |
| Uria [V8](https://github.com/egordev1/Cerebra-AI/actions/runs/51187561041) | 25,4 цикл | 2 400 | Фигуры: 13/16; объекты 28/30 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51187561041/job/158097944634) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51187561041/artifacts/17605261003) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51187561041/artifacts/17603873090) |
| Uria [V9](https://github.com/egordev1/Cerebra-AI/actions/runs/51196368008) | 16,8 цикл | 2 400 | Фигуры: 12/16; объекты 24/30; dual 0/20 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51196368008/job/158128033773) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51196368008/artifacts/17607748300) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51196368008/artifacts/17606564148) |
| Uria [V10](https://github.com/egordev1/Cerebra-AI/actions/runs/51203226475) | 12,7 цикл | 2 400 | Фигуры: 12/16; sketch style 18/24 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51203226475/job/158151239199) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51203226475/artifacts/17610178238) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51203226475/artifacts/17609928828) |
| Uria [V11](https://github.com/egordev1/Cerebra-AI/actions/runs/51209260054) | 26,1 цикл | 2 200 | Фигуры: 14/16; sketch class 11/24 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51209260054/job/158171480910) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51209260054/artifacts/17613788935) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51209260054/artifacts/17612864316) |
| Uria [V12](https://github.com/egordev1/Cerebra-AI/actions/runs/51217424883) | 30,8 цикл | 2 200 | Фигуры: 16/16; heldout 8/8; иной seed 2/8 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51217424883/job/158198768603) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51217424883/artifacts/17617703539) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51217424883/artifacts/17617581930) |
| Uria [V13](https://github.com/egordev1/Cerebra-AI/actions/runs/51235303009) | 21,7 цикл | 2 400 | Фигуры 14/16; Heldout 8/8; объекты 16/30, photo style+class 10/24 (proxy) | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51235303009/job/158258307955) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51235303009/artifacts/17623756842) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51235303009/artifacts/17622089856) |
| Lexia [V1](https://github.com/egordev1/Cerebra-AI/actions/runs/51172226679) | 20,0 оптим. | 2 954 | C# 2/10, C++ 2/10; новые 0/18 | Экспериментальная; не развёрнута | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51172226679/job/158044799368) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51172226679/artifacts/17597258680) |
| Lexia [V2](https://github.com/egordev1/Cerebra-AI/actions/runs/51178161506) | 20,0 оптим. | 2 517 | C#/C++ 4/10; новые константы 8/16; новые семейства 0/8 | Экспериментальная; не развёрнута | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51178161506/job/158065339629) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51178161506/artifacts/17600491028) |
| Lexia [V3](https://github.com/egordev1/Cerebra-AI/actions/runs/51185287149) | 20,0 оптим. | 3 945 | C#/C++ 8/18; Python 11/18; fresh 0/16 | Экспериментальная; не развёрнута | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51185287149/job/158090073662) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51185287149/artifacts/17600919522) |
| Lexia [V4](https://github.com/egordev1/Cerebra-AI/actions/runs/51191677629) | 20,0 оптим. | 3 056 | C#/C++ 10/26; Python 8/18; fresh 3/16 | Экспериментальная; не развёрнута | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51191677629/job/158112060921) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51191677629/artifacts/17605562028) |
| Lexia [V5](https://github.com/egordev1/Cerebra-AI/actions/runs/51199035381) | 20,0 оптим. | 2 470 | C#/C++ 12/34; Python 10/18; fresh 0/16 | Экспериментальная; не развёрнута | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51199035381/job/158137071311) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51199035381/artifacts/17608609047) |
| Lexia [V6](https://github.com/egordev1/Cerebra-AI/actions/runs/51205512178) | 20,0 оптим. | 2 520 | C#12/42 C++14/42 Python9/18; fresh 0/14 | Экспериментальная; не развёрнута | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51205512178/job/158158846155) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51205512178/artifacts/17612027666) |
| Lexia [V7](https://github.com/egordev1/Cerebra-AI/actions/runs/51213415218) | 20,0 оптим. | 2 355 | C#/C++14/49 Python10/18; fresh 0/14 | Экспериментальная; не развёрнута | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51213415218/job/158185430669) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51213415218/artifacts/17614468682) |
| Lexia [V8](https://github.com/egordev1/Cerebra-AI/actions/runs/51222380017) | 20,0 оптим. | 2 135 | Старые 43/130; fresh 6/14; новые семейства 0/8 | Экспериментальная; не развёрнута | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51222380017/job/158215314113) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51222380017/artifacts/17618988232) |

### 22.12.2026 — завершено (МСК)

| Модель | Запуски | Оптимизатор, мин | Цикл, мин | Шаги |
|---|---:|---:|---:|---:|
| Lumina | 3 | 48,5 | — | 20 402 |
| Uria | 4 | — | 66,9 | 6 700 |

| Модель / версия | Мин.¹ | Шаги | Проверенный тест | Статус версии | Отчёт и файлы |
|---|---:|---:|---|---|---|
| Lumina [V1 10M](https://github.com/egordev1/Cerebra-AI/actions/runs/51109033417) | — | ≥900 SFT | В журнале подтверждено 900 SFT шагов; полная сумма шагов и чистое время не измерены | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51109033417/job/157824113011) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51109033417/artifacts/17568644176) |
| Lumina [V6](https://github.com/egordev1/Cerebra-AI/actions/runs/51137926758) | 28,5 оптим. | 7 200 | Свежий тест 5/15; старый 2/20 (V1 3/20) | Рабочая версия (отдельное решение) | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51137926758/job/157925597132) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51137926758/artifacts/17584156199) |
| Lumina [V8](https://github.com/egordev1/Cerebra-AI/actions/runs/51159357964) | 20,0 оптим. | 13 202 | Диалог V8: 1/10; пары 12/16 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51159357964/job/158000222847) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51159357964/artifacts/17593335478) |
| Uria [V1](https://github.com/egordev1/Cerebra-AI/actions/runs/51137664621) | 16,9 цикл | 1 000 | Фигуры: 1/16 (сравнение в V2) | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51137664621/job/157924695673) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51137664621/artifacts/17582209177) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51137664621/artifacts/17580799666) |
| Uria [V2](https://github.com/egordev1/Cerebra-AI/actions/runs/51142927993) | 13,0 цикл | 1 500 | Фигуры: 0/16 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51142927993/job/157943148682) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51142927993/artifacts/17585170178) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51142927993/artifacts/17583971955) |
| Uria [V3](https://github.com/egordev1/Cerebra-AI/actions/runs/51149688678) | 17,5 цикл | 2 400 | Фигуры: 12/16; heldout 6/8 | Рабочая версия (отдельное решение) | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51149688678/job/157966632332) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51149688678/artifacts/17587856434) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51149688678/artifacts/17587403962) |
| Uria [V4](https://github.com/egordev1/Cerebra-AI/actions/runs/51158817988) | 19,5 цикл | 1 800 | Фигуры: 7/16 | Эксперимент; развёртывание не подтверждено | [журнал задания](https://github.com/egordev1/Cerebra-AI/actions/runs/51158817988/job/157998369346) · [архив](https://github.com/egordev1/Cerebra-AI/actions/runs/51158817988/artifacts/17592156432) · [PNG/отчёт](https://github.com/egordev1/Cerebra-AI/actions/runs/51158817988/artifacts/17591916777) |

¹ Чистый оптимизатор и цикл обучения — разные определения времени.

## Активные/ожидающие проверки

| Модель | Запуск | Статус снимка |
|---|---|---|
| Lumina | [V15](https://github.com/egordev1/Cerebra-AI/actions/runs/51235180504) | in_progress / не завершён |
| Lexia | [V9](https://github.com/egordev1/Cerebra-AI/actions/runs/51235452990) | in_progress / не завершён |

## Обновление

Без Python-пакетов и без запуска обучения: из корня репозитория:

```bash
python docs/training-calendar/refresh.py
python docs/training-calendar/refresh.py --fetch
python docs/training-calendar/refresh.py --fetch --only 51235180504 --only 51235303009 --only 51235452990
```

`--fetch` использует установленный GitHub CLI (`gh`) и текущий доступ только для чтения метаданных, журналов и артефактов. В коде нет токенов. Для добавления нового проверяемого запуска:

```bash
python docs/training-calendar/refresh.py --add Lumina V16 RUN_ID JOB_ID V16_FINAL_SUMMARY lumina --fetch
```

Замените RUN_ID и JOB_ID на точные числовые ID. Схемы: `lumina`, `lexia`, `uria`; маркер берётся из фактической строки финального JSON-отчёта. Повторный запуск с тем же ID не дублирует запись. Если журнал недоступен, новая метрика остаётся неизвестной; ранее проверенные данные сохраняются. Поле `production` в снимке меняется отдельно после подтверждённого развёртывания; refresh не назначает рабочие версии. Скрипт обновляет только локальные `snapshot.json`, `README.md`, `calendar.svg`, не выполняет Git push, workflow dispatch или deploy.

**Источники:** [журнал Actions репозитория](https://github.com/egordev1/Cerebra-AI/actions), первичные отчёты и ссылки выше. JSON-снимок — [snapshot.json](snapshot.json).
