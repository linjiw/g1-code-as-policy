const DEMOS = {
  "captions": "WEBVTT\n\n00:00:00.200 --> 00:00:03.700\nG1 在 MuJoCo 中跨过门槛。\n\n00:00:04.000 --> 00:00:07.700\n同一套纯代码策略，面对不同场景。\n\n00:00:08.000 --> 00:00:11.800\n最高一秒水平速度达到 1.87 米每秒。\n\n00:00:12.000 --> 00:00:15.800\n限时 4.48 秒的急弯，独立复测 15 次全部通过。\n\n00:00:16.000 --> 00:00:19.800\n在碎石之间选落脚点，77 条碎石路线全部通过。\n\n00:00:20.000 --> 00:00:23.800\n半速回放，起跳、过槛、落地。\n\n00:00:24.000 --> 00:00:27.800\n压低身体，穿过净高 0.76 米的低梁。\n\n00:00:28.000 --> 00:00:31.800\n深度图和激光雷达记录周围空间。\n\n00:00:32.000 --> 00:00:37.500\n三站连续导航，原始时长 56.66 秒，五倍速播放。\n\n00:00:37.800 --> 00:00:43.800\n全程 19.38 米，依次经过三个目标点。\n\n00:00:44.000 --> 00:00:47.800\n长通道与随机新布局。新布局组完成 188 条路线。\n\n00:00:48.000 --> 00:00:51.800\n主测 2,549 条路线，28 组中有 24 组成功率达到 99%。\n\n00:00:52.000 --> 00:00:55.800\n导航层 1,851 行，完整控制链共 6,714 行。\n\n00:00:56.000 --> 00:00:59.800\nCode as Policy  ·  29 个关节，零神经网络。\n",
  "stats": {
    "arena/ltrain-dzs2": {
      "all": [
        43,
        43,
        43,
        43
      ],
      "dev": [
        21,
        21,
        21,
        21
      ],
      "test": [
        22,
        22,
        22,
        22
      ]
    },
    "arena/ltrain-dzf1": {
      "all": [
        60,
        60,
        60,
        60
      ],
      "dev": [
        19,
        19,
        19,
        19
      ],
      "test": [
        41,
        41,
        41,
        41
      ]
    },
    "wbp/wbpd-foot-dev": {
      "all": [
        30,
        30,
        30,
        null
      ],
      "dev": [
        13,
        13,
        13,
        null
      ],
      "test": [
        17,
        17,
        17,
        null
      ]
    },
    "gemini/wbpd-foot": {
      "all": [
        30,
        30,
        30,
        30
      ],
      "dev": [
        13,
        13,
        13,
        13
      ],
      "test": [
        17,
        17,
        17,
        17
      ]
    },
    "wbp/ltrain-dzf1": {
      "all": [
        60,
        58,
        58,
        null
      ],
      "dev": [
        19,
        19,
        19,
        null
      ],
      "test": [
        41,
        39,
        39,
        null
      ]
    },
    "wbp/ltrain-dz1": {
      "all": [
        60,
        60,
        60,
        null
      ],
      "dev": [
        28,
        28,
        28,
        null
      ],
      "test": [
        32,
        32,
        32,
        null
      ]
    },
    "wbp/wbpd-clutter-dev": {
      "all": [
        56,
        56,
        56,
        null
      ],
      "dev": [
        27,
        27,
        27,
        null
      ],
      "test": [
        29,
        29,
        29,
        null
      ]
    },
    "wbp/ltrain-stand1": {
      "all": [
        120,
        120,
        120,
        null
      ],
      "dev": [
        58,
        58,
        58,
        null
      ],
      "test": [
        62,
        62,
        62,
        null
      ]
    },
    "gemini/comprehensive": {
      "all": [
        111,
        109,
        109,
        105
      ],
      "dev": [
        56,
        56,
        56,
        54
      ],
      "test": [
        55,
        53,
        53,
        51
      ]
    },
    "gemini/house-dev": {
      "all": [
        94,
        94,
        94,
        94
      ],
      "dev": [
        48,
        48,
        48,
        48
      ],
      "test": [
        46,
        46,
        46,
        46
      ]
    },
    "gemini/hta": {
      "all": [
        74,
        73,
        73,
        73
      ],
      "dev": [
        23,
        23,
        23,
        23
      ],
      "test": [
        51,
        50,
        50,
        50
      ]
    },
    "arena/studio": {
      "all": [
        8,
        8,
        8,
        8
      ],
      "dev": [
        5,
        5,
        5,
        5
      ],
      "test": [
        3,
        3,
        3,
        3
      ]
    },
    "arena/halo-v3-val": {
      "all": [
        94,
        94,
        94,
        94
      ],
      "dev": [
        48,
        48,
        48,
        48
      ],
      "test": [
        46,
        46,
        46,
        46
      ]
    },
    "arena/vlearn-v5": {
      "all": [
        210,
        210,
        210,
        210
      ],
      "dev": [
        91,
        91,
        91,
        91
      ],
      "test": [
        119,
        119,
        119,
        119
      ]
    },
    "arena/ltrain-low1": {
      "all": [
        120,
        120,
        120,
        120
      ],
      "dev": [
        58,
        58,
        58,
        58
      ],
      "test": [
        62,
        62,
        62,
        62
      ]
    },
    "arena/ltrain-dz1": {
      "all": [
        60,
        59,
        59,
        59
      ],
      "dev": [
        28,
        27,
        27,
        27
      ],
      "test": [
        32,
        32,
        32,
        32
      ]
    },
    "arena/showcase": {
      "all": [
        12,
        12,
        12,
        12
      ],
      "dev": [
        6,
        6,
        6,
        6
      ],
      "test": [
        6,
        6,
        6,
        6
      ]
    },
    "matched/55": {
      "all": [
        275,
        274,
        275,
        274
      ],
      "dev": [
        115,
        114,
        115,
        114
      ],
      "test": [
        160,
        160,
        160,
        160
      ]
    },
    "wbp/ltrain-low1": {
      "all": [
        120,
        120,
        120,
        null
      ],
      "dev": [
        58,
        58,
        58,
        null
      ],
      "test": [
        62,
        62,
        62,
        null
      ]
    },
    "wbp/house-dev": {
      "all": [
        94,
        94,
        94,
        null
      ],
      "dev": [
        48,
        48,
        48,
        null
      ],
      "test": [
        46,
        46,
        46,
        null
      ]
    },
    "wbp/arena-dev": {
      "all": [
        176,
        176,
        176,
        null
      ],
      "dev": [
        78,
        78,
        78,
        null
      ],
      "test": [
        98,
        98,
        98,
        null
      ]
    },
    "gemini/showcase": {
      "all": [
        12,
        12,
        12,
        12
      ],
      "dev": [
        6,
        6,
        6,
        6
      ],
      "test": [
        6,
        6,
        6,
        6
      ]
    },
    "gemini/play-builtins": {
      "all": [
        8,
        8,
        8,
        8
      ],
      "dev": [
        5,
        5,
        5,
        5
      ],
      "test": [
        3,
        3,
        3,
        3
      ]
    },
    "gemini/ltrain-low": {
      "all": [
        51,
        51,
        51,
        51
      ],
      "dev": [
        25,
        25,
        25,
        25
      ],
      "test": [
        26,
        26,
        26,
        26
      ]
    },
    "gemini/flow-panels": {
      "all": [
        7,
        7,
        7,
        7
      ],
      "dev": [
        3,
        3,
        3,
        3
      ],
      "test": [
        4,
        4,
        4,
        4
      ]
    },
    "rooms": {
      "all": [
        188,
        188,
        188,
        188
      ],
      "dev": [
        64,
        64,
        64,
        64
      ],
      "test": [
        124,
        124,
        124,
        124
      ]
    },
    "tour": {
      "all": [
        188,
        188,
        188,
        188
      ],
      "dev": [
        64,
        64,
        64,
        64
      ],
      "test": [
        124,
        124,
        124,
        124
      ]
    },
    "novel": {
      "all": [
        188,
        188,
        188,
        188
      ],
      "dev": [
        64,
        64,
        64,
        64
      ],
      "test": [
        124,
        124,
        124,
        124
      ]
    }
  },
  "clips": {
    "tour": [
      "tour",
      56.66,
      19.38,
      0.737
    ],
    "chain": [
      "arena/vlearn-v5",
      34.1,
      19.72,
      0.632
    ],
    "gem": [
      "gemini/hta",
      28.1,
      13.15,
      1.059
    ],
    "maze": [
      "novel",
      25.58,
      11.67,
      0.559
    ],
    "office": [
      "matched/55",
      21.16,
      10.84,
      0.561
    ],
    "slalom": [
      "matched/55",
      18.5,
      9.61,
      0.674
    ],
    "rocks": [
      "arena/ltrain-dzf1",
      22.16,
      7.57,
      0.422
    ],
    "duck": [
      "arena/halo-v3-val",
      14.46,
      4.8,
      0.407
    ],
    "jump": [
      "arena/ltrain-dzf1",
      17.98,
      7.34,
      0.746
    ],
    "wbp": [
      "wbp/wbpd-foot-dev",
      17.2,
      7.1,
      1.044
    ],
    "sprint": [
      "arena/ltrain-dzs2",
      6.38,
      9.3,
      1.868
    ],
    "bend": [
      "arena/ltrain-dzs2",
      3.96,
      4.67,
      1.499
    ]
  },
  "examples": [
    "def turn_speed(cruise, curvature, side_limit):\n    \"\"\"Cap speed so lateral acceleration stays within budget.\"\"\"\n    from math import sqrt\n\n    if curvature == 0:\n        return cruise\n    limit = sqrt(side_limit / abs(curvature))\n    return min(cruise, limit)",
    "def supported_steps(sites, foot_radius, margin):\n    \"\"\"Keep round footprints inside the supporting surface.\"\"\"\n    needed = foot_radius + margin\n    return [\n        (x, y)\n        for x, y, edge_distance in sites\n        if edge_distance >= needed\n    ]",
    "def duck_height(beam, upright, lowest, margin):\n    \"\"\"Find the tallest feasible posture under a beam.\"\"\"\n    height = min(upright, beam - margin)\n    if height < lowest:\n        return None\n    return height",
    "def arc_clears(peak, start, end, height, margin):\n    \"\"\"Check a flat obstacle on a unit span from 0 to 1.\"\"\"\n    if not 0 <= start <= end <= 1:\n        raise ValueError(\"Obstacle lies outside the span\")\n    # A concave arc is lowest at one of the two edges.\n    low = min(4 * peak * x * (1 - x) for x in (start, end))\n    return low >= height + margin",
    "def visit_count(path, goals, radius):\n    \"\"\"Count targets reached in order along a sampled path.\"\"\"\n    from math import dist\n\n    done = 0\n    for xy in path:\n        if done < len(goals) and dist(xy, goals[done]) <= radius:\n            done += 1\n    return done",
    "def combine_ranges(depth, lidar):\n    \"\"\"Fuse aligned radial depth columns and lidar beams.\"\"\"\n    from math import isfinite\n\n    result = []\n    for column in zip(*depth, lidar, strict=True):\n        valid = (r for r in column if r > 0 and isfinite(r))\n        result.append(min(valid, default=None))\n    return result"
  ],
  "lines": [
    300,
    77,
    177,
    113,
    116,
    45
  ]
};
