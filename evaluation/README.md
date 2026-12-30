# TripTune Random Forest evaluation

This standalone Java program evaluates the current `public.user_interactions` table with the same Weka `RandomForest` class used by the application. It runs a fixed-seed, stratified 10-fold cross-validation grouped by the exact six-feature vector, so repeated vectors are not split between train and test folds.

The program connects with settings from `src/main/resources/application.properties`, executes a read-only query, and does not modify application code or database records. The interaction table has no user/session identifier; grouping by identical feature vectors is only a leakage-control proxy and is not user- or session-grouped validation.

## Run on Windows

From the project root in PowerShell:

```powershell
$root = (Get-Location).Path
$eval = Join-Path $root 'evaluation'
.\mvnw.cmd -q "-Dmdep.outputFile=$env:TEMP\triptune-runtime-classpath.txt" dependency:build-classpath
$cp = (Get-Content "$env:TEMP\triptune-runtime-classpath.txt" -Raw).Trim()
New-Item -ItemType Directory -Force -Path "$eval\build" | Out-Null
javac -encoding UTF-8 -cp $cp -d "$eval\build" "$eval\RandomForestCrossValidation.java"
java '-Djava.awt.headless=true' -cp "$eval\build;$cp" RandomForestCrossValidation `
  "$root\src\main\resources\application.properties" "$eval\results" 20261229
```

The final argument is the fixed seed. If omitted, the program uses `20261229`.

## Outputs

- `results/evaluation_report.txt`: data snapshot, fold setup, metrics, and limitations.
- `results/metrics.csv`: accuracy, positive-class and weighted metrics, and confusion counts.
- `results/folds.csv`: per-fold class counts and accuracy.
- `results/classification_performance.png`: measured metric graph.
- `results/confusion_matrix.png`: measured confusion matrix.

The evaluated database snapshot can change as new interactions are saved. Re-run the program before reporting results from a later snapshot.
