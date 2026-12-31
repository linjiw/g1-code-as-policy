const DEMOS = {
  clips: {
    tour: {
      seconds: 56.66,
      metres: 19.38,
    },
    chain: {
      seconds: 34.1,
      metres: 19.72,
    },
    gem: {
      seconds: 28.1,
      metres: 13.15,
    },
    maze: {
      seconds: 25.58,
      metres: 11.67,
    },
    office: {
      seconds: 21.16,
      metres: 10.84,
    },
    slalom: {
      seconds: 18.5,
      metres: 9.61,
    },
    rocks: {
      seconds: 22.16,
      metres: 7.57,
    },
    duck: {
      seconds: 14.46,
      metres: 4.8,
    },
    jump: {
      seconds: 17.98,
      metres: 7.34,
    },
    wbp: {
      seconds: 17.2,
      metres: 7.1,
    },
    sprint: {
      seconds: 6.38,
      metres: 9.3,
    },
    bend: {
      seconds: 3.96,
      metres: 4.67,
    },
  },
  examples: [
    `def turn_speed(
    speed, curvature, side_limit
):
    from math import sqrt

    bend = abs(curvature)
    if bend == 0:
        return speed
    limit = sqrt(side_limit / bend)
    return min(speed, limit)`,
    `def supported_steps(
    sites, foot_radius, margin
):
    needed = foot_radius + margin
    return [
        (x, y)
        for x, y, edge in sites
        if edge >= needed
    ]`,
    `def duck_height(
    beam, upright, lowest, margin
):
    room = beam - margin
    height = min(upright, room)
    if height < lowest:
        return None
    return height`,
    `def arc_clears(
    peak, start, end, height, margin
):
    def arc(x):
        return 4 * peak * x * (1 - x)

    low = min(arc(start), arc(end))
    return low >= height + margin`,
    `def visit_count(path, goals, radius):
    from math import dist

    done = 0
    for xy in path:
        if done == len(goals):
            break
        goal = goals[done]
        if dist(xy, goal) <= radius:
            done += 1
    return done`,
    `def nearest(readings):
    from math import isfinite

    valid = [
        r for r in readings
        if r > 0 and isfinite(r)
    ]
    return min(valid, default=None)`,
  ],
  captions:
    "WEBVTT\n\n00:00:00.200 --> 00:00:03.700\nG1 在仿真中跨过门槛。\n\n00:00:04.000 --> 00:00:07.700\n同一套代码，走过不同房间。\n\n00:00:08.000 --> 00:00:11.800\n最快的一秒走了 1.87 米。\n\n00:00:12.000 --> 00:00:15.800\n15 次急弯测试，全部在 4.48 秒内完成。\n\n00:00:16.000 --> 00:00:19.800\n77 条碎石路线全部通过。\n\n00:00:20.000 --> 00:00:23.800\n起跳、跨过门槛、落地。半速回放。\n\n00:00:24.000 --> 00:00:27.800\n俯身穿过离地 76 厘米的横梁。\n\n00:00:28.000 --> 00:00:31.800\n相机和激光测量距离，颜色越暖表示物体越近。\n\n00:00:32.000 --> 00:00:37.500\n一次走完三站。五倍速回放。\n\n00:00:37.800 --> 00:00:43.800\n全程 19.38 米，用时约 57 秒。\n\n00:00:44.000 --> 00:00:47.800\n穿过长廊，走进新房间。\n\n00:00:48.000 --> 00:00:51.800\n2,549 次仿真测试通过 2,542 次。\n28 组中有 24 组成功率达到 99%。\n\n00:00:52.000 --> 00:00:55.800\n控制程序共 6,714 行，其中 1,851 行负责导航。\n\n00:00:56.000 --> 00:00:59.800\n代码控制 29 个关节，无需神经网络。\n",
};
