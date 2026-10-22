import argparse
import numpy as np
import pandas as pd


def mean_ci95(values):
    """Return mean and 95% confidence interval half-width."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = arr.mean()
    if arr.size == 1:
        return mean, 0.0
    std = arr.std(ddof=1)
    half = 1.96 * std / np.sqrt(arr.size)
    return mean, half


def summarize(df, criterion, group_cols=("image", "method")):
    """Compute mean ¡À 95% CI of a single criterion for each group."""
    rows = []
    for keys, sub in df.groupby(list(group_cols)):
        mean, half = mean_ci95(sub[criterion].values)
        row = dict(zip(group_cols, keys)) if isinstance(keys, tuple) else {group_cols[0]: keys}
        row["mean"] = mean
        row["ci95"] = half
        rows.append(row)
    return pd.DataFrame(rows)


def per_method_table(df, criterion):
    """Aggregate over all images for each method, as in Table 6."""
    rows = []
    for method, sub in df.groupby("method"):
        mean, half = mean_ci95(sub[criterion].values)
        rows.append({"method": method, "mean": mean, "ci95": half})
    return pd.DataFrame(rows).sort_values("mean", ascending=False)


def per_image_table(df, criterion):
    """Per-image ¡Á method MOS, matching the layout of Table 6."""
    return summarize(df, criterion, group_cols=("method", "image"))


def main():
    parser = argparse.ArgumentParser(description="MOS statistics for the mural inpainting study")
    parser.add_argument("--csv", type=str, required=True,
                        help="CSV with columns: image, method, rater, structure, color, culture")
    parser.add_argument("--out_dir", type=str, default=".",
                        help="directory to write summary CSVs")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    required = {"image", "method", "rater", "structure", "color", "culture"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must contain columns: %s" % ", ".join(sorted(required)))

    criteria = ["structure", "color", "culture"]
    labels = {
        "structure": "Structural integrity",
        "color": "Color plausibility",
        "culture": "Cultural semantic consistency",
    }

    # Overall MOS: average of the three criteria per (image, method, rater)
    df["mos"] = df[criteria].mean(axis=1)

    for criterion in criteria + ["mos"]:
        per_method = per_method_table(df, criterion)
        per_image = per_image_table(df, criterion)

        out_method = f"{args.out_dir}/mos_{criterion}_per_method.csv"
        out_image = f"{args.out_dir}/mos_{criterion}_per_image.csv"
        per_method.to_csv(out_method, index=False)
        per_image.to_csv(out_image, index=False)

        print("\n===== %s =====" % labels.get(criterion, "Overall MOS"))
        print("Per-method average (mean ¡À 95% CI):")
        for _, row in per_method.iterrows():
            print("  %-12s %.3f ¡À %.3f" % (row["method"], row["mean"], row["ci95"]))
        print("Detailed per-image results written to %s and %s"
              % (out_method, out_image))


if __name__ == "__main__":
    main()