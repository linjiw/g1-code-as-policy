// Predict jumps in a separate flat-ground model. Only robot contacts are enabled.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mujoco/mujoco.h>

extern "C" int simulate(const mjModel *m, const mjData *s, const double *pd, const double *commands,
                        double *out, int batch, int ticks) {
    constexpr int active[] = {0, 3, 4, 14, 15};
    mjData *d = mj_makeData(m);
    if (!d)
        return 1;
    // Scene boxes precede the 45 robot geometries. The calibrated indices
    // below assume a floor plane at index 0 followed by the robot.
    const int offset = m->body_geomadr[1] - 1;
    const double *sizes = m->geom_size + 3 * offset;
    const double *positions = d->geom_xpos + 3 * offset;
    const double *rotations = d->geom_xmat + 9 * offset;
    for (int i = 0; i < batch; ++i) {
        mj_resetData(m, d);
        std::memcpy(d->qpos, s->qpos, 36 * sizeof(double));
        std::memcpy(d->qvel, s->qvel, 35 * sizeof(double));
        std::memcpy(d->qacc_warmstart, s->qacc_warmstart, 35 * sizeof(double));
        for (int j = 0; j < ticks; ++j) {
            const double *u = commands + 29 * (i * ticks + j);
            double *a = out + 36 * (i * ticks + j);
            a[5] = -5;
            a[6] = a[7] = a[26] = 5;
            for (int l = 0; l < 4; ++l) {
                for (int k = 0; k < 29; ++k)
                    d->ctrl[k] = std::clamp(pd[k] * (u[k] - d->qpos[k + 7]), -pd[29 + k], pd[29 + k]);
                mj_step(m, d);
                double angle = std::asin(-d->xmat[15]);
                a[5] = std::max(a[5], angle);
                a[6] = std::min(a[6], angle);
                a[7] = std::min(a[7], d->qpos[2]);
                // Signed clearance to a virtual 30 cm by 22 cm sill along the sagittal axis.
                for (int id : {3, 7, 12, 16}) {
                    double radius = sizes[id * 3];
                    for (int h = -3; h <= 3; ++h) {
                        double t = h * sizes[id * 3 + 1] / 3;
                        double x = positions[id * 3] + t * rotations[id * 9 + 2];
                        double z = positions[id * 3 + 2] + t * rotations[id * 9 + 8];
                        a[26] = std::min(a[26], std::max(std::abs(x - .464) - .15, z - .22) - radius);
                    }
                }
            }
            mj_subtreeVel(m, d);
            a[0] = d->subtree_com[3];
            a[1] = d->subtree_com[5];
            a[2] = d->subtree_linvel[3];
            a[3] = d->subtree_linvel[5];
            a[4] = d->subtree_angmom[4];
            a[8] = d->qpos[2];
            a[9] = d->qvel[4];
            for (int k = 0; k < 2; ++k) {
                double t = (2 * k - 1) * .093;
                a[10 + 2 * k] = positions[21] + t * rotations[65];
                a[11 + 2 * k] = positions[23] + t * rotations[71];
            }
            a[14] = positions[69];
            a[15] = positions[71];
            for (int k = 0; k < 5; ++k) {
                a[16 + k] = d->qpos[7 + active[k]];
                a[21 + k] = d->qvel[6 + active[k]];
            }
            a[27] = d->subtree_linvel[4];
            a[28] = d->subtree_com[4];
            a[29] = d->subtree_angmom[3];
            a[30] = (positions[22] + positions[49]) * .5;
            a[31] = positions[48];
            a[32] = positions[50];
            a[33] = std::acos(std::clamp(d->xmat[17], -1., 1.));
            a[34] = d->qvel[3];
            a[35] = d->qpos[4];
        }
    }
    mj_deleteData(d);
    return 0;
}
