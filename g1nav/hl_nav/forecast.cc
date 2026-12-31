// Simulate independent motion continuations in a separate mjData.
// No episode state, random stream, reward, or target score is available here.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void cost(const mjModel* m, const double* q, const double* v, const double* pd,
                     const double* candidates, double* scores, int count, int length) {
    mjData* d = mj_makeData(m);
    int feet[] = {mj_name2id(m, mjOBJ_BODY, "left_ankle_roll_link"),
                  mj_name2id(m, mjOBJ_BODY, "right_ankle_roll_link")};
    int floor = mj_name2id(m, mjOBJ_GEOM, "floor");
    for (int i=0; i<count; ++i) {
        mj_resetData(m,d);
        mju_copy(d->qpos,q,m->nq);
        mju_copy(d->qvel,v,m->nv);
        double J=0, margin=0, low=1, tilt=0;
        bool hit=false;
        for (int k=0; k<length; ++k) {
            const double* u=candidates+(i*length+k)*29;
            for (int sub=0; sub<4; ++sub) {
                for (int j=0; j<29; ++j) {
                    const double a=pd[j]*(u[j]-d->qpos[j+7]);
                    d->ctrl[j]=std::clamp(a,-pd[29+j],pd[29+j]);
                }
                mj_step(m,d);
                low=std::min(low,d->qpos[2]);
                tilt=std::max(tilt, d->qpos[4]*d->qpos[4]+d->qpos[5]*d->qpos[5]);
                for (int j=0; j<d->ncon; ++j)
                    for (int g : d->contact[j].geom)
                        if (g!=floor && m->geom_bodyid[g]==0) hit=true;
            }
            if (k<length-5) continue;
            mj_subtreeVel(m,d);
            double center[3]={};
            for (int foot : feet) {
                for (int j=0; j<3; ++j) {
                    const auto r=d->xmat+9*foot+j*3;
                    center[j]+=.5*(d->xpos[3*foot+j]+.035*(r[0]-r[2]));
                }
                J+=.05*std::abs(d->xmat[9*foot+6]);
            }
            double h=std::max(.15,d->subtree_com[5]);
            double factor=1/(m->body_subtreemass[1]*h);
            auto vel=d->subtree_linvel+3;
            auto H=d->subtree_angmom+3;
            double ex=d->subtree_com[3]-center[0]+(vel[0]+H[1]*factor)*std::sqrt(h/9.81);
            double ey=d->subtree_com[4]-center[1]+(vel[1]-H[0]*factor)*std::sqrt(h/9.81);
            double error=std::hypot(ex,ey);
            margin=std::max(margin,error);
            J+=error*(k+1==length ? 23 : 4) + .18*std::hypot(vel[0],vel[1])
               +.16*std::abs(vel[2]) + 5*std::abs(center[2])
               +.085*std::abs(d->qvel[4]) + .45*std::abs(d->xmat[15]+.49)
               + .07*std::abs(d->qvel[3]) + .36*std::abs(d->qpos[21]-.42)
               + .01*(std::abs(d->qvel[6])+std::abs(d->qvel[9])+std::abs(d->qvel[10]));
        }
        scores[i]=J+std::max(0.,margin-.07)*6+std::max(0.,tilt-.136)*145+
                  std::max(0.,.425-low)*80 + (hit||low<.385||tilt>.150 ? 1000.:0.);
    }
    mj_deleteData(d);
}
