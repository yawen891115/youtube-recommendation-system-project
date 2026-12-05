# Data

100,000 real plays from **KuaiRand-Pure** (Kuaishou), rebuilt by `scripts/prepare_kuairand.py`.
Source: Gao et al., "KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed
Videos", CIKM 2022, <https://kuairand.com>, licensed CC BY-SA 4.0. This subset is shared under the
same licence.

| File | Rows | Columns |
| --- | ---: | --- |
| `users.csv` | 4,088 | `user_id`, `user_active_degree`, `is_lowactive_period`, `is_live_streamer`, `is_video_author`, `follow_user_num`, `fans_user_num`, `friend_user_num`, `register_days` |
| `videos.csv` | 7,583 | `video_id`, `creator_id`, `category`, `duration_sec`, `video_type`, `upload_type`, `upload_date` |
| `interactions_cleaned.csv` | 100,000 | `user_id`, `video_id`, `watch_time`, `liked`, `shared`, `long_view`, `timestamp` |

A play is a logged standard-feed row with `is_click == 1`. `liked`, `shared` and `long_view` come
from `is_like`, `is_forward` and `long_view`. Users are drawn at random (seed 42) until their plays
reach 100,000; the earliest 100,000 plays form the dataset. The catalog is every video in
`video_features_basic_pure.csv`; `category` is its first tag.

```bash
python scripts/prepare_kuairand.py --download                    # rebuild from the Zenodo archive
python scripts/prepare_kuairand.py --download --mirror github    # or from the GitHub mirror
sha256sum -c checksums.sha256                                    # run inside data/
python -m src.data_validation                                    # schema checks and distributions
```
