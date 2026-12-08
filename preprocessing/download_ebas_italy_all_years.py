#!/usr/bin/env python3
"""Download public EBAS Level-2 hourly O3 observations for Italy.

The request includes every year that can overlap the time axis of the local
monitor NetCDF (1973–2026). EBAS exports invalid flagged values as missing when
``Flags = none`` is selected.
"""
from __future__ import annotations

from pathlib import Path

import requests
from bs4 import BeautifulSoup


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MONITOR_DIR = DATA_DIR / "monitorSite"
OUTPUT = MONITOR_DIR / "ebas_italy_all_years" / "ebas_italy_o3_1973_2026.zip"
ROOT = "https://ebas-data.nilu.no/"


def hidden_fields(html: str) -> dict[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    return {
        node["name"]: node.get("value", "")
        for node in soup.select("input[type=hidden][name]")
    }


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing download: {OUTPUT}")

    session = requests.Session()
    response = session.get(ROOT, timeout=60)
    response.raise_for_status()
    data = hidden_fields(response.text)
    data["ctl00$EbasDisclaimer$btnOK"] = "Ok"
    response = session.post(ROOT, data=data, timeout=60)
    response.raise_for_status()

    data = hidden_fields(response.text)
    data.update(
        {
            "ctl00$MainHolder$EbasFilter$NationListBox": "IT380ITA",
            "ctl00$MainHolder$EbasFilter$ComponentListBox": "ozone",
            "ctl00$MainHolder$EbasFilter$MatrixListBox": "air",
            "ctl00$MainHolder$EbasFilter$FromTimeDropDownList": "1973",
            "ctl00$MainHolder$EbasFilter$ToTimeDropDownList": "2026",
            "__EVENTTARGET": "ctl00$MainHolder$EbasFilter$ButtonDisplayDataSetsList",
        }
    )
    response = session.post(f"{ROOT}Default.aspx", data=data, timeout=120)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    selectable = soup.select('input[name$="checkBoxDataSets"]:not([disabled])')
    if not selectable:
        raise RuntimeError("EBAS returned no publicly downloadable Italian hourly O3 datasets")

    data = hidden_fields(response.text)
    for checkbox in selectable:
        data[checkbox["name"]] = "on"
    data.update(
        {
            "ctl00$MainHolder$FilterDateListBox$ComplexTime": "FromToRadioButton",
            "ctl00$MainHolder$FilterDateListBox$FromDateTimeRadDateTimePicker": "1973-01-01-00-00-00",
            "ctl00$MainHolder$FilterDateListBox$FromDateTimeRadDateTimePicker$dateInput": "1973-01-01-00-00-00",
            "ctl00_MainHolder_FilterDateListBox_FromDateTimeRadDateTimePicker_dateInput_text": "1973-01-01 00:00",
            "ctl00$MainHolder$FilterDateListBox$ToDateTimeRadDateTimePicker": "2026-12-31-23-00-00",
            "ctl00$MainHolder$FilterDateListBox$ToDateTimeRadDateTimePicker$dateInput": "2026-12-31-23-00-00",
            "ctl00_MainHolder_FilterDateListBox_ToDateTimeRadDateTimePicker_dateInput_text": "2026-12-31 23:00",
            "ctl00$MainHolder$FilterDateListBox$rblFormat": "NasaAmes",
            "ctl00$MainHolder$FilterDateListBox$rblExpand": "false",
            "ctl00$MainHolder$FilterDateListBox$rblFlags": "none",
            "__EVENTTARGET": "ctl00$MainHolder$FilterDateListBox$btnDownload",
        }
    )
    response = session.post(response.url, data=data, timeout=600)
    response.raise_for_status()
    if not response.content.startswith(b"PK\x03\x04"):
        raise RuntimeError(f"Expected ZIP from EBAS, received {response.headers.get('content-type')}: {response.text[:300]}")
    OUTPUT.write_bytes(response.content)
    print(f"Downloaded {len(selectable)} public EBAS data groups to {OUTPUT}")


if __name__ == "__main__":
    main()
