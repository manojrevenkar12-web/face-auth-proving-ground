# 2. Releases are gated per cohort, with intervals

Status: accepted

A candidate can improve the aggregate false non-match rate while regressing for one group of users (in the
dev study: low-end phones). A gate on the aggregate alone ships it. Every release is therefore compared with
production on the same selfies, per skin-tone and device cohort, and blocked if any cohort's increase is above
zero at 99% confidence (identities resampled). The aggregate must be non-inferior at 95%, and the pair of
models must fit the phone budget in MACs and int8 weight bytes.

The cohort test uses 99% because nine cohorts are tested at once; at 95% a candidate no better and no worse
than production would be blocked by chance about a third of the time.
