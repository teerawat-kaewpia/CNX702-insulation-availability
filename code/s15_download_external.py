"""Download the open external data used in s15 (run once; standard library only).

  METAR, Chiang Mai International Airport (VTCC), Iowa Environmental Mesonet ASOS/AWOS archive
  https://mesonet.agron.iastate.edu/request/download.phtml
  NASA POWER hourly point data (CERES SYN1deg irradiance, MERRA-2 meteorology), https://power.larc.nasa.gov/

Files go to ../external_raw/{metar,power}. Afterwards run `py -I s15a_sanitize_external.py` and `py s15_external.py`.
"""
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "external_raw")
METAR_URL = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=VTCC&data=tmpf&data=dwpf&data=relh&data=p01m&data=skyc1"
             "&year1=2017&month1=11&day1=1&year2=2025&month2=1&day2=2&tz=Etc%2FUTC&format=onlycomma&latlon=no&missing=M&trace=T"
             "&direct=yes&report_type=3&report_type=4")
POWER_URL = ("https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=ALLSKY_SFC_SW_DWN,T2M,RH2M,WS10M&community=RE"
             "&longitude=98.93&latitude=18.92&start={s}&end={e}&format=CSV&time-standard=UTC")


def fetch(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
        f.write(r.read())
    print(path, os.path.getsize(path))


if __name__ == "__main__":
    fetch(METAR_URL, os.path.join(RAW, "metar", "VTCC_2017_2024.csv"))
    for y in range(2020, 2025):
        s = f"{y}1201" if y == 2020 else f"{y}0101"
        fetch(POWER_URL.format(s=s, e=f"{y}1231"), os.path.join(RAW, "power", f"{y}.csv"))
