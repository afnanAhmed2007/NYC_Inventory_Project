#!/usr/bin/env python3
"""Build the CS 210 final report PDF for afnan_project."""

from pathlib import Path

from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Final_Report_NYC_Street_Infrastructure.pdf"


def styles():
    base = getSampleStyleSheet()
    title = ParagraphStyle(
        "ReportTitle",
        parent=base["Title"],
        fontName="Times-Bold",
        fontSize=14,
        leading=18,
        alignment=TA_CENTER,
        spaceAfter=6,
    )
    subtitle = ParagraphStyle(
        "ReportSubtitle",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=12,
        leading=15,
        alignment=TA_CENTER,
        spaceAfter=2,
    )
    heading = ParagraphStyle(
        "ReportHeading",
        parent=base["Heading1"],
        fontName="Times-Bold",
        fontSize=12,
        leading=16,
        spaceBefore=14,
        spaceAfter=8,
    )
    body = ParagraphStyle(
        "ReportBody",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=11,
        leading=15,
        alignment=TA_JUSTIFY,
        spaceAfter=9,
    )
    bullet = ParagraphStyle(
        "ReportBullet",
        parent=body,
        leftIndent=12,
        spaceAfter=4,
    )
    mono = ParagraphStyle(
        "ReportMono",
        parent=body,
        fontName="Courier",
        fontSize=10,
        leading=13,
        leftIndent=10,
        spaceAfter=8,
    )
    footer = ParagraphStyle(
        "ReportFooter",
        parent=base["Normal"],
        fontName="Times-Roman",
        fontSize=9,
        alignment=TA_CENTER,
    )
    return title, subtitle, heading, body, bullet, mono, footer


def bullets(items, style):
    return ListFlowable(
        [ListItem(Paragraph(item, style), leftIndent=8, bulletColor="black") for item in items],
        bulletType="bullet",
        start="•",
        leftIndent=18,
        bulletFontName="Times-Roman",
        bulletFontSize=11,
    )


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 9)
    canvas.drawCentredString(letter[0] / 2, 0.55 * inch, f"{doc.page}")
    canvas.restoreState()


def build():
    title, subtitle, heading, body, bullet, mono, _ = styles()
    story = []

    story.append(Paragraph("Final Report: NYC Street Infrastructure Project", title))
    story.append(Paragraph("Afnan Ahmed", subtitle))
    story.append(Paragraph("CS 210: Data Management in Data Science", subtitle))
    story.append(Spacer(1, 10))

    # 1
    story.append(Paragraph("1. Project Definition", heading))
    story.append(
        Paragraph(
            "This project builds a reproducible data pipeline and SQLite database that help "
            "New York City Department of Transportation (DOT) staff see where street-maintenance "
            "work is concentrated, which open requests are at risk of going past due, and where "
            "new volume is likely to appear in the coming weeks. The proposal framed three "
            "questions that still drive the final system: Where are street-related complaints "
            "concentrated by district or borough? What conditions travel with those complaints? "
            "Which areas have unfinished work, and where are issues likely to arise again?",
            body,
        )
    )
    story.append(
        Paragraph(
            "Those questions matter because DOT's workload is large and rising. The agency "
            "maintains about 6,300 miles of streets, highways, and plazas, plus hundreds of "
            "bridges and hundreds of thousands of traffic signals. Fiscal Year 2026 reporting "
            "cited in the proposal put about 73.8% of streets in Good condition, 25.8% Fair, and "
            "0.5% Poor, while average time to close a 311 pothole request rose from roughly two "
            "days to four and pothole work orders rose from about 34,440 to 41,352. The practical "
            "problem is not a lack of raw open data. 311 requests, pavement inspections, weather, "
            "and population already exist in separate portals. A borough desk still cannot easily "
            "join them into one district-week picture of concentration, risk, and return work.",
            body,
        )
    )
    story.append(
        Paragraph(
            "The finished project in the <font name='Courier'>afnan_project</font> folder answers "
            "those questions end to end. A single command downloads and cleans the sources, loads "
            "them into <font name='Courier'>data/nyc_infrastructure.sqlite</font>, trains two "
            "supervised models against a fixed time holdout, and writes the forecasts and scores "
            "back into the database. A Streamlit page then reads only that database and shows "
            "totals, model comparison charts, a district-level actual-versus-predicted series, "
            "next-week rankings, and citywide exploratory charts. The work maps directly onto "
            "CS 210: large-file handling and cleaning, relational design and SQL transformation, "
            "exploratory analysis and visualization, and machine-learning evaluation against "
            "simple baselines. A classmate or grader who has never seen the project before should "
            "be able to rebuild it from this folder and this report alone.",
            body,
        )
    )

    # 2
    story.append(Paragraph("2. Novelty and Importance", heading))
    story.append(
        Paragraph(
            "The project was motivated by the scale of street maintenance in New York City and by "
            "public attention on pothole repair after a high-volume campaign early in Mayor "
            "Mamdani's term. Existing city tools already publish 311 service requests and Street "
            "Pavement Ratings. Academic work such as urban-incident prediction that joins "
            "government ratings with crowdsourced 311 reports shows that combining those signals "
            "can improve forecasts. What this project adds is not a new neural architecture. It "
            "adds a transparent, course-scale system of record that a reader can rebuild from the "
            "folder alone.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Importance comes from three design choices. First, the database stores zeros for "
            "district-week cells with no requests, so quiet districts remain visible instead of "
            "disappearing from joins. Second, past-due status is defined with explicit SQL rules "
            "(due date when present; otherwise a 14-day window), so labels are reproducible. "
            "Third, every model is forced to beat a simple baseline on a calendar holdout before "
            "its predictions are stored. That combination turns open data into a desk-ready "
            "history plus a checked forecast, without requiring the user to re-clean million-row "
            "CSVs by hand. The same design also supports teaching goals: a grader can audit "
            "cleaning steps in <font name='Courier'>load_audit</font>, re-run the pipeline, and "
            "compare stored metrics without trusting a one-off notebook state.",
            body,
        )
    )

    # 3
    story.append(Paragraph("3. Data and Methodology", heading))
    story.append(
        Paragraph(
            "Four public sources feed the database. 311 Service Requests "
            "(NYC Open Data <font name='Courier'>erm2-nwe9</font>) supply street-related "
            "complaints created on or after January 1, 2022. Ten complaint types are kept and "
            "mapped into eight groups: Street Condition, Sidewalk Condition, Highway Condition, "
            "Street Light Condition, Traffic Signal Condition, Curb Condition, Bridge Condition, "
            "and Street Sign. Street Pavement Ratings "
            "(<font name='Courier'>6yyb-pb25</font>) provide length-weighted Good / Fair / Poor "
            "shares by borough (Good is 8–10, Fair is 4 up to 8, Poor is below 4). Because the "
            "pavement file has no community-district key, every district inherits its borough's "
            "share. Community District boundaries "
            "(<font name='Courier'>5crt-au7u</font>) define the 59 residential districts. "
            "Population comes from the NYC DCP 2020 Census community-district profile PDF in "
            "<font name='Courier'>reference/</font>, parsed with <font name='Courier'>pdftotext</font>. "
            "Daily Central Park weather comes from Open-Meteo and is rolled up to Monday-start "
            "weeks. Relative to the original proposal, ACS table B01003 and the census-tract "
            "equivalency file were not needed once the DCP district profile and district GeoJSON "
            "were enough for population and geometry.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Cleaning and labeling follow fixed rules. Requests without a usable community board, "
            "created date, or mapped complaint type are dropped. Street names are normalized and "
            "shortened. A request is flagged <font name='Courier'>came_back</font> when the same "
            "borough, complaint group, and both cross streets had a prior close within 90 days. "
            "A request is labeled past due (<font name='Courier'>left_unfixed = 1</font>) when it "
            "closes after its due date, or after 14 days when no due date exists; closes before "
            "open stay unlabeled; requests still inside the window stay unlabeled. Hours to close "
            "are stored only when the close is not earlier than the open. Weeks are Monday-start "
            "complete weeks from 2022-01-03 through the last finished week in the extract.",
            body,
        )
    )
    story.append(
        Paragraph(
            "The analytical grain for demand is one row per community district, complaint group, "
            "and week in <font name='Courier'>weekly_demand</font>, including zero-count weeks, "
            "plus a rate per 10,000 residents. Machine learning uses that panel for counts and "
            "request-level features for past-due scoring. Features for weekly counts include week "
            "of year, borough, freeze-thaw days, precipitation, snow, fair-or-poor pavement share, "
            "population, and last year's count, with short lags and district/type identity added "
            "for gradient boosting. Past-due features include complaint group, pothole flag, "
            "borough, pavement share, month, weather, and same-morning backlog of still-open "
            "requests. The last 12 complete weeks are the holdout. Nothing is split at random.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Three count models compete: same-district same-group count from 52 weeks earlier "
            "(seasonal baseline), Poisson regression on scaled features, and "
            "HistGradientBoostingRegressor with Poisson loss. The lowest holdout mean absolute "
            "error (MAE) wins and is written to <font name='Courier'>load_forecast</font>. Three "
            "past-due models compete: each group's historical rate, logistic regression, and "
            "HistGradientBoostingClassifier. The highest holdout average precision wins and is "
            "written to <font name='Courier'>unfixed_score</font>. Metrics for every candidate "
            "are stored in <font name='Courier'>model_metric</font>.",
            body,
        )
    )

    # 4
    story.append(Paragraph("4. Implementation", heading))
    story.append(
        Paragraph(
            "The reader who opens <font name='Courier'>afnan_project</font> should start with "
            "<font name='Courier'>README.md</font>. After installing Python packages from "
            "<font name='Courier'>requirements.txt</font> and Poppler's "
            "<font name='Courier'>pdftotext</font>, one command builds everything:",
            body,
        )
    )
    story.append(Paragraph("python3 pipeline.py", mono))
    story.append(
        Paragraph(
            "<font name='Courier'>pipeline.py</font> runs four stages. "
            "<font name='Courier'>load_sources</font> downloads or reuses cached files under "
            "<font name='Courier'>data/</font> (paged 311 and pavement CSVs, weather JSON, "
            "district GeoJSON, and population text). "
            "<font name='Courier'>clean_sources</font> builds in-memory frames, assigns "
            "districts and weeks, flags came-back requests, and aggregates pavement. "
            "<font name='Courier'>push_database</font> recreates "
            "<font name='Courier'>data/nyc_infrastructure.sqlite</font> from "
            "<font name='Courier'>schema.sql</font>, inserts the cleaned tables, then runs three "
            "SQL scripts: <font name='Courier'>UNFIXED_SQL</font> labels past-due status, "
            "<font name='Courier'>HOURS_SQL</font> stores hours to close, and "
            "<font name='Courier'>WEEKLY_SQL</font> fills the full district × group × week grid. "
            "A checksum confirms that the sum of weekly counts equals the number of complaints "
            "in calendar weeks. <font name='Courier'>train_models</font> clears and reloads "
            "<font name='Courier'>load_forecast</font>, <font name='Courier'>unfixed_score</font>, "
            "and <font name='Courier'>model_metric</font>. "
            "<font name='Courier'>pipeline.ipynb</font> is the same pipeline split into notebook "
            "cells for inspection.",
            body,
        )
    )
    story.append(
        Paragraph(
            "The schema is relational with foreign keys enabled. "
            "<font name='Courier'>borough</font> parents "
            "<font name='Courier'>community_district</font> and "
            "<font name='Courier'>district_pavement</font>. "
            "<font name='Courier'>complaint</font> points at a district, borough, complaint type, "
            "and optional agency. <font name='Courier'>complaint_type</font> maps the ten raw "
            "311 names into eight groups, and <font name='Courier'>type_group_list</font> stores "
            "those group names for the weekly cross join. "
            "<font name='Courier'>week_calendar</font>, "
            "<font name='Courier'>weather_day</font>, and "
            "<font name='Courier'>weather_week</font> hold the timeline and Central Park weather. "
            "<font name='Courier'>weekly_demand</font> is the management grain: one row per "
            "district, group, and week, with complaint count, rate per 10k residents, unfixed "
            "count, and came-back count. <font name='Courier'>load_audit</font> records how many "
            "rows each cleaning step kept or dropped. "
            "<font name='Courier'>load_forecast</font>, "
            "<font name='Courier'>unfixed_score</font>, and "
            "<font name='Courier'>model_metric</font> store predictions and evaluation numbers so "
            "the dashboard never retrains on page load. A reader can inspect the live file with "
            "<font name='Courier'>sqlite3 data/nyc_infrastructure.sqlite</font>.",
            body,
        )
    )
    story.append(
        Paragraph(
            "The interface is <font name='Courier'>app.py</font>. After the database exists, run:",
            body,
        )
    )
    story.append(Paragraph("python3 -m streamlit run app.py", mono))
    story.append(
        Paragraph(
            "The page shows request totals, which model won each task, an actual-versus-predicted "
            "chart for one chosen district and complaint group, next week's predicted counts by "
            "district, citywide weekly volume, volume and past-due share by complaint group, and "
            "borough charts for fair-or-poor pavement, average hours to close, and came-back "
            "share. All charts are Plotly queries against SQLite. For a first-time reader, the "
            "intended path through the folder is: read <font name='Courier'>README.md</font>, "
            "skim <font name='Courier'>schema.sql</font>, run "
            "<font name='Courier'>pipeline.py</font> (or step through "
            "<font name='Courier'>pipeline.ipynb</font>), open the Streamlit app, and optionally "
            "query the SQLite file directly. Dependencies are listed in "
            "<font name='Courier'>requirements.txt</font> (pandas, NumPy, scikit-learn, "
            "Streamlit, Plotly).",
            body,
        )
    )

    # 5
    story.append(Paragraph("5. Results and Evaluation", heading))
    story.append(
        Paragraph(
            "On the completed extract used for this report, the pipeline downloaded 1,065,755 "
            "311 rows and kept 994,793 after cleaning. About 70,962 rows lacked a usable "
            "community board and were dropped. 327,164 kept requests were flagged as came-back "
            "within 90 days. The database holds 59 community districts, 256 finished Monday "
            "weeks (2022-01-03 through 2026-11-23), 5 borough pavement rows, 2,159 weather days, "
            "and 120,832 district-week demand rows. Among labeled requests, 830,453 closed on "
            "time, 149,049 went past due, and 15,291 remained unlabeled because they were still "
            "inside the scoring window. Street Condition is the largest group by volume; Curb "
            "Condition has the highest past-due share among groups with substantial volume.",
            body,
        )
    )
    story.append(
        Paragraph(
            "For weekly counts, the holdout is the last 12 complete weeks "
            "(2026-09-07 through 2026-11-23 in this extract). Seasonal baseline MAE was 4.514 "
            "requests per district-group-week. Poisson regression was worse at 6.911. Histogram "
            "gradient boosting improved to 3.103 and was selected. Relative to last year's "
            "count, that is about a 31% reduction in absolute error on the holdout. The stored "
            "forecast therefore uses boosting for the holdout weeks and for the first future "
            "week; the next three Mondays (2026-11-30 through 2026-12-21) use the seasonal "
            "fallback when the selected model is not rolled forward step by step. That design "
            "matches the proposal goal of a checked forecast without pretending that four-week "
            "weather futures are known.",
            body,
        )
    )
    story.append(
        Paragraph(
            "For past-due scoring, the group-rate baseline reached average precision 0.334. "
            "Logistic regression underperformed that baseline (0.196 average precision, about "
            "0.575 ROC AUC). The gradient boosting classifier reached 0.506 average precision "
            "and about 0.799 ROC AUC on the holdout and was selected. The classifier was fit on "
            "a stratified sample of 250,000 labeled requests from before the holdout and then "
            "used to score later requests into <font name='Courier'>unfixed_score</font>. Those "
            "metrics are also written into <font name='Courier'>model_metric</font> and plotted "
            "on the Streamlit page so a reader can see that the stored models beat the baselines "
            "they were required to beat. In proposal language: the database integrates the "
            "sources into one week-and-district answer, and the ML pieces beat simple history "
            "rather than merely restating it.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Exploratory charts from the same database support the operational story. Citywide "
            "weekly volume shows seasonal structure across the 256 finished weeks. Pavement "
            "fair-or-poor share differs by borough in this extract: about 54% in the Bronx and "
            "Queens, about 48% in Manhattan, about 45% in Staten Island, and about 36% in "
            "Brooklyn. Average hours to close and came-back share also vary by borough, which is "
            "consistent with the project goal of pointing crews toward uneven workload rather "
            "than a single citywide average. Among labeled requests, Street Condition is often "
            "closed quickly relative to groups such as Street Light or Curb Condition, which "
            "show higher past-due shares. Next-week rankings by district let a user see where "
            "the winning count model expects the most openings for a chosen complaint group. "
            "Together, the SQL totals, holdout metrics, and charts show that the three proposal "
            "questions can be answered from one rebuilt database rather than from ad hoc "
            "spreadsheet joins.",
            body,
        )
    )

    # 6
    story.append(Paragraph("6. Limitations", heading))
    story.append(
        Paragraph(
            "Several limits should stay visible when interpreting the results. 311 measures who "
            "called, not every physical defect, so quieter neighborhoods can look healthier than "
            "they are. One Central Park weather station stands in for the whole city. Pavement "
            "ratings are the latest borough-level survey, not that morning's street condition, "
            "and every district inside a borough shares the same pavement features. Highway and "
            "Bridge Condition types are in the type map, but kept volume in this extract is "
            "dominated by street, signal, light, sidewalk, sign, and curb complaints.",
            body,
        )
    )
    story.append(
        Paragraph(
            "The past-due label uses due dates when present and a 14-day rule otherwise; that is "
            "a transparent proxy for SLA risk, not a claim about every internal DOT work-order "
            "system. Came-back depends on both cross streets being filled in, so incomplete "
            "geography understates repeats. Poisson regression did not beat the seasonal "
            "baseline here, which is itself a useful negative result: not every richer model "
            "helps. Models are trained on a fixed calendar holdout and can drift as policy or "
            "staffing changes. The Streamlit page summarizes risk and volume; it does not "
            "replace field inspection. A high past-due probability is a triage signal, not a "
            "reason to ignore a new urgent call.",
            body,
        )
    )

    # 7
    story.append(Paragraph("7. Changes After Proposal", heading))
    story.append(
        Paragraph(
            "The finished <font name='Courier'>afnan_project</font> keeps the proposal's core: "
            "one SQLite database joining 311, pavement, weather, and district population; SQL "
            "labels for past-due and weekly demand; two model families writing "
            "<font name='Courier'>load_forecast</font> and "
            "<font name='Courier'>unfixed_score</font>; and an interactive screen over the "
            "database. Several details changed for clarity and feasibility.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Data sources were simplified. The proposal listed ACS B01003 and a "
            "tract-to-NTA/CDTA equivalency file. The project instead parses the official DCP "
            "community-district census profile and joins district geometry from the community "
            "district GeoJSON, which already lines up with 311 community boards. Pavement was "
            "planned as street segments assigned into districts; because the rating file lacks a "
            "district key, the implementation stores one length-weighted borough row and "
            "documents that grain on the charts. Population lives on "
            "<font name='Courier'>community_district</font> rather than a separate "
            "<font name='Courier'>district_population</font> table. The count baseline became "
            "last year's same week (52-week lag), which is stronger for seasonal street work "
            "than a one-week lag. The past-due baseline became each complaint group's historical "
            "rate before the holdout.",
            body,
        )
    )
    story.append(
        Paragraph(
            "Relative to the earlier mockup in <font name='Courier'>final_project</font>, the "
            "submission app is narrower on purpose. The mockup was a full maintenance-desk view: "
            "borough/district/week filters, a choropleth map of predicted or past-due load, "
            "feature-importance / factor tables, management SQL in "
            "<font name='Courier'>queries.sql</font>, and extra schema objects such as "
            "<font name='Courier'>factor_importance</font>, "
            "<font name='Courier'>duration_by_borough</font>, "
            "<font name='Courier'>dataset_meta</font>, and pothole-season views. "
            "<font name='Courier'>afnan_project</font> keeps the same database spine and the "
            "same two model competitions, but presents results through a shorter Streamlit page "
            "focused on totals, which model won, one-district forecast charts, next-week "
            "rankings, and citywide EDA. Schema extras that only served the mockup were dropped "
            "so the folder a grader opens matches what the pipeline actually fills.",
            body,
        )
    )
    story.append(
        Paragraph(
            "The interim report noted that <font name='Courier'>train_models</font> was still "
            "empty and that forecast tables might need schema updates later. That gap is closed "
            "in the final pipeline: <font name='Courier'>schema.sql</font> now includes "
            "<font name='Courier'>load_forecast</font>, "
            "<font name='Courier'>unfixed_score</font>, and "
            "<font name='Courier'>model_metric</font>, and both winning models beat their "
            "baselines on the holdout. Challenges called out earlier also shaped the final "
            "code: weather downloads retry with a shorter end date after certificate or archive "
            "failures; 311 pages of 50,000 rows are cached so later runs do not re-download; and "
            "progress logging was added because the first 311 page can sit for minutes before "
            "rows appear. Those engineering choices are part of the implementation story, not "
            "side notes.",
            body,
        )
    )

    # 8
    story.append(Paragraph("8. References", heading))
    refs = [
        "NYC Open Data. 311 Service Requests from 2010 to Present. Dataset erm2-nwe9. https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9",
        "NYC Open Data. Street Pavement Rating. Dataset 6yyb-pb25. https://data.cityofnewyork.us/Transportation/Street-Pavement-Rating/2cav-chqw",
        "NYC Open Data. Community Districts. Dataset 5crt-au7u.",
        "NYC Department of City Planning, Population Division. 2020 Census Data for Community Districts / NYC Neighborhoods (September 2021 profile PDF used in reference/).",
        "Open-Meteo. Historical Weather API (Central Park daily series). https://open-meteo.com/",
        "New York City Department of Transportation. Agency reporting on street condition ratings and pothole workload (proposal context, Fiscal Year 2026 materials).",
        "Related literature noted in the proposal: urban incident prediction work that integrates government pavement ratings with NYC 311 crowdsourced reports.",
        "Software: Python; pandas; NumPy; scikit-learn; SQLite; Streamlit; Plotly; Poppler pdftotext.",
    ]
    for ref in refs:
        story.append(Paragraph(ref, bullet))

    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "How to reproduce from this folder: create a virtual environment, "
            "<font name='Courier'>pip install -r requirements.txt</font>, install Poppler, run "
            "<font name='Courier'>python3 pipeline.py</font>, then "
            "<font name='Courier'>python3 -m streamlit run app.py</font>. Bulk downloads and the "
            "SQLite file are written under <font name='Courier'>data/</font> and are gitignored.",
            body,
        )
    )

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=letter,
        leftMargin=1 * inch,
        rightMargin=1 * inch,
        topMargin=0.9 * inch,
        bottomMargin=0.85 * inch,
        title="Final Report: NYC Street Infrastructure Project",
        author="Afnan Ahmed",
    )
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
