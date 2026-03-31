# Hyperparameter search for monolingual RoBERT
# 5 seeds × 2 learning rates = 10 runs
# Pick the model with best dev unseen F1, then evaluate on test

$seeds = @(42, 43, 44, 45, 46)
$lrs = @(2e-5, 3e-5)

$total = $seeds.Count * $lrs.Count
$run = 0

foreach ($seed in $seeds) {
    foreach ($lr in $lrs) {
        $run++
        $outputDir = "outputs/robert_seed${seed}_lr${lr}"
        Write-Host "========================================" -ForegroundColor Cyan
        Write-Host "Run $run/$total | Seed=$seed | LR=$lr" -ForegroundColor Cyan
        Write-Host "Output: $outputDir" -ForegroundColor Cyan
        Write-Host "========================================" -ForegroundColor Cyan

        python -m src.main --experiment monolingual_robert --fp16 --seed $seed --learning_rate $lr --output_dir $outputDir

        if ($LASTEXITCODE -ne 0) {
            Write-Host "FAILED: Seed=$seed LR=$lr" -ForegroundColor Red
        } else {
            Write-Host "DONE: Seed=$seed LR=$lr" -ForegroundColor Green
        }
    }
}

# Find best model by reading results.json from each run
Write-Host "`n========================================" -ForegroundColor Yellow
Write-Host "Finding best model..." -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Yellow

$bestF1 = 0
$bestDir = ""

foreach ($seed in $seeds) {
    foreach ($lr in $lrs) {
        $resultsPath = "outputs/robert_seed${seed}_lr${lr}/best_model/results.json"
        if (Test-Path $resultsPath) {
            $results = Get-Content $resultsPath | ConvertFrom-Json
            $f1 = $results.unseen_f1
            Write-Host "Seed=$seed LR=$lr => Unseen F1: $([math]::Round($f1, 2))%"
            if ($f1 -gt $bestF1) {
                $bestF1 = $f1
                $bestDir = "outputs/robert_seed${seed}_lr${lr}/best_model"
            }
        }
    }
}

Write-Host "`nBest model: $bestDir (Unseen F1: $([math]::Round($bestF1, 2))%)" -ForegroundColor Green

# Evaluate best model on test set
if ($bestDir -ne "") {
    Write-Host "`nEvaluating best model on TEST set..." -ForegroundColor Yellow
    python -m src.main --evaluate --model_dir $bestDir
}
