# Physical AI kDB project

Builds a knowledge database (kDB) from 31 papers on VLA models. An agent reads each paper and pulls out the models, datasets training data and results. Every fact points back to the place in the PDF it came from so that it can be checked.

## TO SETUP

Use gitbash:


- uv sync
- uv run python download_papers.py
- uv run kdb lake init --team nico-f

The model used was Gemma 4 31B through OpenRouter. The API key is read from the 'OPENROUTER_API_KEY' environment variable and is not saved within the repo.

## COMMANDS
- kdb ingest 'pdf': Reads a paper and adds its facts to the lake.
- kdb ask "Question": Answers a question with only the rows inside of the lake.
- kdb ask ... --show: Opens a picture of the cited piece of the PDF.
- kdb ask ... --save: Saves the answer back to the lake.
- kdb history: Shows the past questions and answers.
- kdb find-contested: Finds the papers that report different numbers for the same model and conditions
- kdb export 'folder': Used to copy the lake out for submission.
- kdb findings 'snapshot': Drafts what changed in the lake since a snapshot.

## HOW ASK WORKS:
The model answers a question by searching through the lake with the following tools: 'find', 'results', 'training', 'row', 'saved_answers', and a read only 'sql'. Any claim must cite a row within the lake and if the lake does not have the answer, that is stated instead of guessing.

## STORAGE
- kdb/: Has the ontology and the highlighted PDFs, also tracked within git.
- lake/: Contains the tables and is not within git. This is exported to Google Drive.
- history.sqlite: Logs every question that is asked and its corresponding answer.

## CHECKS USED
- uv run okf-validate kdb: Checks that every page in kdb/ follows the OKF format. As such each page has the fields it needs and any link between pages or terms are real
- uv run okf-ground kdb: Check that all facts are grounded. Ensures that each quotes is found on the page of the PDF it's cited from and that each highlight points to a real section of a PDF.
- uv run pytest: Runs the tests within tests/. Each text gives the code a fake answer in place of the real model's and verifies that the code is handling that answer correctly. For example, dropping a quote that isn't on a page. This also helps keep cost down since no real model is used tests are free and fast.
- uv run okf-restore 'export folder' 'new folder': Rebuilds the data lake from an export to ensure the export is complete and can be reopened.

## SUBMISSIONS
- Submission 1: 30 papers, lake snapshot 231 --> within 'nico-f-231' folder in Google Drive shared drive.
- Submission 2: LIBERO-Plus added, lake snapshot 236 --> within 'nico-f-236' folder in the Google Drive shared drive, see 'findings-report.pdf'

## LINKS TO DRIVE

https://drive.google.com/drive/folders/1JXJxH_qitRTlxv8Bzx4m0nGSoisUCXLG?usp=sharing

https://drive.google.com/drive/folders/1U62SVKi7N16bvHkWe0-tTovEKYBnXnrT?usp=sharing
