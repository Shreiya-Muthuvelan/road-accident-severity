# RoadSense AI

RoadSense AI is the Streamlit cockpit for the Road Accident Severity project.

From the repository root:

```powershell
python -m pip install -r dashboard_v2/requirements.txt
cd dashboard_v2
python -m streamlit run app.py
```

Start Streamlit from inside `dashboard_v2` to load its theme configuration. The
bundled model and metadata are used automatically.

## Collision Simulation Cockpit

- Open Simulator to use the supplied RoadSense cockpit. Speed, weather, road
  configuration and vehicle tiles update the top-down illustration immediately.
- The simulator offers 13 scenario inputs in a single panel with selection
  cards and cockpit-style selectors. Additional model fields use the scenario defaults. The road tile sets the default junction fields. Straight
  and Curve share the non-junction mapping because the model has no curvature
  feature. Motorcycle and heavy goods vehicle cards set their involvement flags.
- Run a severity prediction and save that result as Scenario A. Edit the inputs
  and run Scenario B to see the percentage-point difference and changed inputs.
  Comparisons and draft inputs are held in the current Streamlit session.
- Local TreeSHAP uses the bundled classifier and fitted transform. The cockpit
  checks that the contributions reconstruct the predicted probability before
  displaying them. Contributions are in log-odds and grouped by model feature.

Predictions describe model estimates for hypothetical recorded collisions.
Scenario comparisons do not estimate causal effects.

## Model artefacts

The app uses the bundled classifier and fitted transform directly. The simulator
classifies scores at or above 0.50 as Serious / Fatal. When refreshing the model export, run
`python dashboard_v2/export_model.py` from the repository root. The export
uses the project's existing training protocol and writes the classifier and
metadata to `dashboard_v2/model/`.

## Deploy a shareable link

The dashboard can be hosted on [Streamlit Community Cloud](https://share.streamlit.io/).
After the current project version is committed and pushed to GitHub:

1. Sign in to Streamlit Community Cloud with the GitHub account that can access
   this repository.
2. Choose **Create app** and select this repository and the `main` branch.
3. Set **Main file path** to `dashboard_v2/app.py`.
4. Deploy. Community Cloud installs the packages from
   `dashboard_v2/requirements.txt` and provides a shareable `*.streamlit.app`
   URL. Send that URL to your professor; they can open the dashboard in a
   browser without installing Python or downloading the project.

The repository must include `dashboard_v2/model/severity_model.pkl` and
`dashboard_v2/model/model_meta.json`; both are used by the hosted app. If the
repository is private, grant Streamlit Community Cloud access to it during
GitHub connection.
