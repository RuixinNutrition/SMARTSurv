# =============================================================================
# verify_sex_coding.R
# -----------------------------------------------------------------------------
# Verify the 0/1 direction of the sex indicator for the two source cohorts whose
# frozen-arm sex mapping was suspended in the CHARLS external replication:
#
#   HEART  : joineR::heart.valve  (aortic valve replacement, 256 patients)
#   CSL    : timereg::csl         (Copenhagen cirrhosis, 446 patients)
#
# Codebook anchors (read before running; the script prints the source tables and
# cross-checks them against the exported Python CSVs):
#
#   HEART  (joineR man/heart.valve.Rd): sex 0 = Male, 1 = Female
#   CSL    (timereg manual, dataset csl): sex 0 = Female, 1 = Male
#
# CSL is additionally suspended because `age` is a centered deviation
# (age at inclusion minus 60), not raw age; that issue is independent of sex.
#
# Run:  Rscript verify_sex_coding.R
# =============================================================================

## ---- 0. paths ---------------------------------------------------------------
here <- getwd()
csv_heart <- file.path(here, "smartsurv", "data", "data_heartvalve.csv")
csv_csl   <- file.path(here, "smartsurv", "data", "data_csl.csv")
out_csv   <- file.path(here, "results", "sex_coding_verified.csv")

## ---- 1. HEART: joineR::heart.valve -----------------------------------------
## Codebook: sex 0 = Male, 1 = Female.
if (!requireNamespace("joineR", quietly = TRUE)) {
  install.packages("joineR", repos = "https://cloud.r-project.org")
}
library(joineR)

data(heart.valve)
heart <- heart.valve

cat("\n===== HEART (joineR::heart.valve) =====\n")
cat("object class:", class(heart), "\n")
str(heart$sex)
cat("source sex table (all rows):\n"); print(table(heart$sex, useNA = "ifany"))
if (is.factor(heart$sex)) cat("source sex levels:", levels(heart$sex), "\n")

heart_first <- heart[!duplicated(heart$num), ]
cat("HEART per-patient sex table:\n"); print(table(heart_first$sex))

# Expected harmonized indicator: male = (sex == 0)
heart_first$sex_male <- as.integer(heart_first$sex == 0)
cat("HEART sex_male (1 = male):\n"); print(table(heart_first$sex_male))

# Cross-check against the exported benchmark CSV.
heart_csv <- read.csv(csv_heart, stringsAsFactors = FALSE)
heart_csv_first <- heart_csv[!duplicated(heart_csv$num), ]
stopifnot(nrow(heart_first) == nrow(heart_csv_first))
cat("HEART CSV sex table:\n"); print(table(heart_csv_first$sex))
heart_src <- heart_first$sex[order(heart_first$num)]
heart_ref <- heart_csv_first$sex[order(heart_csv_first$num)]
cat("HEART sex agrees with source:", all(heart_src == heart_ref), "\n")

## ---- 2. CSL: timereg::csl --------------------------------------------------
## Codebook: sex 0 = Female, 1 = Male.
if (!requireNamespace("timereg", quietly = TRUE)) {
  install.packages("timereg", repos = "https://cloud.r-project.org")
}
library(timereg)

data(csl)
cat("\n===== CSL (timereg::csl) =====\n")
cat("object class:", class(csl), "\n")
str(csl$sex)
cat("source sex table (all rows):\n"); print(table(csl$sex, useNA = "ifany"))
if (is.factor(csl$sex)) cat("source sex levels:", levels(csl$sex), "\n")

csl_first <- csl[!duplicated(csl$id), ]
cat("CSL per-patient sex table:\n"); print(table(csl_first$sex))

# Expected harmonized indicator: male = (sex == 1)
csl_first$sex_male <- as.integer(csl_first$sex == 1)
cat("CSL sex_male (1 = male):\n"); print(table(csl_first$sex_male))

# Cross-check against the exported benchmark CSV.
csl_csv <- read.csv(csv_csl, stringsAsFactors = FALSE)
csl_csv_first <- csl_csv[!duplicated(csl_csv$pid), ]
stopifnot(nrow(csl_first) == nrow(csl_csv_first))
cat("CSL CSV fac_sex table:\n"); print(table(csl_csv_first$fac_sex))
csl_src <- csl_first$sex[order(csl_first$id)]
csl_ref <- csl_csv_first$fac_sex[order(csl_csv_first$pid)]
cat("CSL sex agrees with source:", all(csl_src == csl_ref), "\n")

# Sanity check on the centered-age flag for CSL (codebook: age = raw age - 60).
cat("CSL age range (centered deviation; raw age = age + 60):\n")
print(range(csl_first$age, na.rm = TRUE))

## ---- 3. write harmonization mapping for the Python frozen arm ---------------
mapping <- data.frame(
  source    = c("HEART", "CSL"),
  sex_col   = c("sex", "fac_sex"),
  male_code = c(0, 1),
  female_code = c(1, 0),
  codebook  = c("joineR heart.valve: 0=Male, 1=Female",
                "timereg csl: 0=Female, 1=Male"),
  stringsAsFactors = FALSE
)
write.csv(mapping, out_csv, row.names = FALSE)
cat("\nMapping written to:", out_csv, "\n")
print(mapping)

# NOTE: after this check, HEART can re-enable the sex feature in the frozen arm
# with male_code = 0. CSL remains excluded: its age variable is a centered
# deviation (age - 60), and raw age is not available in the exported dataset.
