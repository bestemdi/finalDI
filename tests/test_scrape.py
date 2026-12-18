from feature_store.scrape import parse_page, SENSORS

HTML = ("<html><body><h1>Turbofan</h1><div class='mw-parser-output'>"
        "<p>short</p><p>" + "A turbofan is a type of airbreathing jet engine used in aircraft propulsion. " * 2 +
        "</p></div></body></html>")


def test_parse_page_extracts_title_and_long_paragraphs():
    title, text = parse_page(HTML)
    assert title == "Turbofan" and "turbofan" in text and "short" not in text


def test_sensor_dictionary_complete():
    assert len(SENSORS) == 21 and SENSORS[10][1] == "Ps30"
