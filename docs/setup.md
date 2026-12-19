## Получение оригиналов

~~~powershell
New-Item -ItemType Directory -Force data/raw, tmp, results/data
.venv/Scripts/python src/download_pk.py
curl.exe -fLsS --retry 4 -C - https://github.com/fabiocarrara/deep-parking/releases/download/archive/CNR-EXT_FULL_IMAGE_1000x750.tar -o data/raw/CNR-EXT_FULL_IMAGE_1000x750.tar
curl.exe -fLsS --retry 4 https://github.com/fabiocarrara/deep-parking/releases/download/archive/CNRPark+EXT.csv -o tmp/cnr.csv
~~~

Скрипт PKLot читает официальный архив частями, проверяет коды ответов и длину диапазонов. Для экономии места можно вместо него скачать единым запросом [PKLot.tar.gz](https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz) в data/raw. Не подставлять произвольный файл вместо начала архива.

Сверьте SHA-256 с контрольными суммами использованных исходников до извлечения данных.

~~~powershell
Get-FileHash -Algorithm SHA256 -Path data/raw/PKLot.tar.gz,data/raw/CNR-EXT_FULL_IMAGE_1000x750.tar,tmp/cnr.csv | Format-List
~~~

| Файл | SHA-256 |
|---|---|
| PKLot.tar.gz | e89bbc1dc735298c478688d50c7a682fb3b0076a87b6634923132709f2d2fa9b |
| CNR-EXT_FULL_IMAGE_1000x750.tar | 02a66d936433f02dfceae37a25eb3ee100969ff63eb38d891621e8bf42d1256f |
| cnr.csv | 26416454cb8b184006431d0c149d31beabb8ef65d8eb2212cf4a39914a470dc8 |

При несовпадении проверьте версию источника. Скрипты рассчитаны на Windows с установленными шрифтами Arial.

## Сборка

~~~powershell
.venv/Scripts/python src/test_protocol.py -v
.venv/Scripts/python -X utf8 src/prepare.py index pk cnr
.venv/Scripts/python -X utf8 src/check_data.py
.venv/Scripts/python -X utf8 src/near_summary.py
.venv/Scripts/python -X utf8 src/context.py pk
.venv/Scripts/python -X utf8 src/context.py cnr
.venv/Scripts/python -X utf8 src/verify_data.py
.venv/Scripts/python -X utf8 src/export_hf.py
~~~

