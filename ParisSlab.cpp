#include "ParisSlab.hpp"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>

__attribute__((unused)) __host__ __device__ static inline double sqr(const double x) { return x*x; }

ParisSlab::ParisSlab(const int n[3], const double lo[3], const double hi[3], const int m[3], const int id[3]):
  bytes_(0),
  commStack_(MPI_COMM_NULL),
  commStrips_(MPI_COMM_NULL),
  countStack_(0),
  countStrips_(0),
  divN_(0),
  nh_(0),
  np_(0),
  nphMe_(0),
  nphTask_(0),
  npTask_(0),
  nq_(0),
  nqTask_(0),
  ns_(0),
  nsMe_(0),
  nsStack_(0),
  nStacks_(0),
  nsTask_(0),
  nTasksP_(0),
  nTasksQ_(0),
  nTasksStack_(0)
{
  const int nTasksI = m[0];
  const int nTasksJ = m[1];
  const int nTasksK = m[2];

  const int ni = n[0];
  const int nj = n[1];
  const int nk = n[2];

  const int idi = id[0];
  const int idj = id[1];
  const int idk = id[2];

  const int niTask = (ni+nTasksI-1)/nTasksI;
  const int njTask = (nj+nTasksJ-1)/nTasksJ;
  const int nkTask = (nk+nTasksK-1)/nTasksK;

  long nMaxTask = 0;
  const long nijkTask = long(niTask)*long(njTask)*long(nkTask);
  nMaxTask = std::max(nMaxTask,nijkTask);

  const int idStack = idi;
  const int idp = idj;
  const int idq = idk;

  ns_ = ni;
  nTasksP_ = nTasksJ;
  nTasksQ_ = nTasksK;

  {
    const int color = idStack;
    const int key = idq+nTasksQ_*idp;
    MPI_Comm_split(MPI_COMM_WORLD,color,key,&commStack_);
  }
  nTasksStack_ = 0;
  MPI_Comm_size(commStack_,&nTasksStack_);
  assert(nTasksP_*nTasksQ_ == nTasksStack_);

  np_ = nj;
  npTask_ = njTask;
  nq_ = nk;
  nqTask_ = nkTask;
  nsStack_ = niTask;
  nsTask_ = (nsStack_+nTasksStack_-1)/nTasksStack_;
  countStack_ = nsTask_*npTask_*nqTask_;
  const long nspqTask = long(countStack_)*long(nTasksStack_);
  assert(nspqTask >= nijkTask);
  assert(nspqTask >= long(nsTask_)*long(np_)*long(nq_));
  nMaxTask = std::max(nMaxTask,nspqTask);

  int ids = MPI_PROC_NULL;
  MPI_Comm_rank(commStack_,&ids);
  const int sLo = nsTask_*ids;
  const int sHi = std::min(nsStack_,sLo+nsTask_);
  nsMe_ = std::max(0,sHi-sLo);

  divN_ = 1.0/(double(np_)*double(nq_)*double(ns_));
  int nr[2] = {np_,nq_};
  CHECK(cufftPlanMany(&r2c2_,2,nr,0,0,0,0,0,0,CUFFT_D2Z,nsMe_));
  CHECK(cufftPlanMany(&c2r2_,2,nr,0,0,0,0,0,0,CUFFT_Z2D,nsMe_));
  nh_ = nq_/2+1;
  const long nsphTask = long(nsTask_)*long(np_)*long(2*nh_);
  nMaxTask = std::max(nMaxTask,nsphTask);

  {
    const int key = ids+nTasksStack_*idStack;
    MPI_Comm_split(MPI_COMM_WORLD,0,key,&commStrips_);
  }
  int nTasks = 0;
  MPI_Comm_size(commStrips_,&nTasks);
  assert(nTasksI*nTasksJ*nTasksK == nTasks);

  nStacks_ = nTasksI;
  assert(nTasksStack_*nStacks_ == nTasks);

  const int nph = np_*nh_;
  nphTask_ = (nph+nTasks-1)/nTasks;
  countStrips_ = 2*nphTask_*nsTask_;
  nMaxTask = std::max(nMaxTask,long(countStrips_)*long(nTasks));

  int idph = MPI_PROC_NULL;
  MPI_Comm_rank(commStrips_,&idph);
  const int phLo = idph*nphTask_;
  const int phHi = std::min(nph,phLo+nphTask_);
  nphMe_ = std::max(0,phHi-phLo);
  CHECK(cufftPlanMany(&c2c_,1,&ns_,0,0,0,0,0,0,CUFFT_Z2Z,nphMe_));

  assert(nMaxTask <= long(INT_MAX));
  bytes_ = nMaxTask*sizeof(double);
}

ParisSlab::~ParisSlab()
{
  CHECK(cufftDestroy(c2c_));
  MPI_Comm_free(&commStrips_);
  CHECK(cufftDestroy(c2r2_));
  CHECK(cufftDestroy(r2c2_));
  MPI_Comm_free(&commStack_);

  nTasksStack_ = 0;
  nTasksQ_ = 0;
  nTasksP_ = 0;
  nsTask_ = 0;
  nStacks_ = 0;
  nsStack_ = 0;
  nsMe_ = 0;
  ns_ = 0;
  nqTask_ = 0;
  nq_ = 0;
  npTask_ = 0;
  nphTask_ = 0;
  nphMe_ = 0;
  np_ = 0;
  nh_ = 0;
  divN_ = 0;
  countStrips_ = 0;
  countStack_ = 0;
  bytes_ = 0;
}

#if 0
  commStack_(MPI_COMM_NULL),
  countStrips_(0),
  countStack_(0),
  nh_(0),
  np_(0),
  nphMe_(0),
  npTask_(0),
  nq_(0),
  nqTask_(0),
  nphTask_(0),
  ns_(0),
  nsStack_(0),
  nStacks_(0),
  nsTask_(0),
  nTasksP_(0),
  nTasksQ_(0),
  nTasksStack_(0),
  phLo_(0)
{
  const double ddi = 2.0*M_PI*double(n[0]-1)/(double(n[0])*(hi[0]-lo[0]));
  const double ddj = 2.0*M_PI*double(n[1]-1)/(double(n[1])*(hi[1]-lo[1]));
  const double ddk = 2.0*M_PI*double(n[2]-1)/(double(n[2])*(hi[2]-lo[2]));

  const int nTasksI = m[0];
  const int nTasksJ = m[1];
  const int nTasksK = m[2];

  const int ni = n[0];
  const int nj = n[1];
  const int nk = n[2];

  const int niTask = (ni+nTasksI-1)/nTasksI;
  const int njTask = (nj+nTasksJ-1)/nTasksJ;
  const int nkTask = (nk+nTasksK-1)/nTasksK;

  long nMaxTask = 0;
  const long nijkTask = long(niTask)*long(njTask)*long(nkTask);
  nMaxTask = std::max(nMaxTask,nijkTask);

  const int iLo = niTask*idi;
  const int iHi = std::min(ni,iLo+niTask);
  const int niMe = std::max(0,iHi-iLo);

  ns_ = ni;
  const int nsStackMe = niMe;
  nStacks_ = nTasksI;

  nh_ = nq_/2+1;
  countStack_ = nsTask_*npTask_*nqTask_;
  const long nspqTask = long(countStack_)*long(nTasksStack_);
  assert(nspqTask >= nijkTask);
  assert(nspqTask >= long(nsTask_)*long(np_)*long(nq_));
  nMaxTask = std:max(nMaxTask,nspqTask);

  int ids = MPI_PROC_NULL;
  MPI_Comm_rank(commStack_,&ids);
  const int sLo = nsTask*ids;
  const int sHi = std::min(nsStackMe,sLo+nsTask);
  nsMe_ = std::max(0,sHi-sLo);

  int nTasks = 0;
  MPI_Comm_size(MPI_COMM_WORLD,&nTasks);
  assert(nTasks == nTasksI*nTasksJ*nTasksK);
  assert(nTasks == nStacks_*nTasksStack_);
  const int nph = np_*nh_;
  nphTask_ = (nph+nTasks-1)/nTasks;
  countStrips_ = 2*nphTask*nsTask;
  const long nphsTask = long(countStrips_)*long(nTasks);
  nMaxTask = std::max(nMaxTask,nphsTask);

  int idw = MPI_PROC_NULL;
  MPI_Comm_rank(MPI_COMM_WORLD,&idw);
  phLo_ = nphTask*idw;
  const int phHi = std::min(nph,phLo_+nphTask);
  nphMe_ = std::max(0,phHi-phLo_);

  assert(nMaxTask <= long(INT_MAX));
  bytes_ = nMaxTask*sizeof(double);

  const int nr[2] = {np_,nq_};
  CHECK(cufftPlanMany(&r2c2_,2,nr,0,0,0,0,0,0,CUFFT_D2Z,nsMe_));
  CHECK(cufftPlanMany(&c2c_,1,&ns_,0,0,0,0,0,0,CUFFT_Z2Z,nphMe_));
}

ParisSlab::~ParisSlab()
{
  CHECK(cufftDestroy(c2c_));
  CHECK(cufftDestroy(r2c2_));
  MPI_Comm_free(&commStack_);
  countStack_ = 0;
  bytes_ = 0;
}
#endif

void ParisSlab::solve(const size_t bytes, double *const density, double *const potential, std::vector<TimeStamp> &stamps) const
{
  stamps.clear();
  stamps.push_back({"Total",MPI_Wtime()});

  // Make sure arguments have enough space
  assert(bytes >= bytes_);

  double *const a = density;
  double *const b = potential;

  MPI_Alltoall(a,countStack_,MPI_DOUBLE,b,countStack_,MPI_DOUBLE,commStack_);
  stamps.push_back({"Redistribute 3D blocks to slabs",MPI_Wtime()});

  const int np = np_;
  const int npTask = npTask_;
  const int nq = nq_;
  const int nqTask = nqTask_;
  const int nsMe = nsMe_;
  const int nsTask = nsTask_;
  const int nTasksP = nTasksP_;
  const int nTasksQ = nTasksQ_;

  gpuFor(
    nsMe,nTasksP,npTask,nTasksQ,nqTask,
    GPU_LAMBDA(const int s, const int idp, const int pSrc, const int idq, const int qSrc) {
      const int p = pSrc+npTask*idp;
      const int q = qSrc+nqTask*idq;
      if ((p < np) && (q < nq)) {
        const int ia = q+nq*(p+np*s);
        const int ib = qSrc+nqTask*(pSrc+npTask*(s+nsTask*(idq+nTasksQ*idp)));
        a[ia] = b[ib];
      }
    });

  cufftDoubleComplex *const ac = reinterpret_cast<cufftDoubleComplex*>(a);
  cufftDoubleComplex *const bc = reinterpret_cast<cufftDoubleComplex*>(b);

  CHECK(cufftExecD2Z(r2c2_,a,bc));

  const int nh = nh_;

  gpuFor(
    np,nh,nsMe,
    GPU_LAMBDA(const int p, const int h, const int s) {
      const int ia = s+nsTask*(h+nh*p);
      const int ib = h+nh*(p+np*s);
      ac[ia] = bc[ib];
    });

  CHECK(cudaDeviceSynchronize());
  stamps.push_back({"2D Real-to-Complex FFT",MPI_Wtime()});

  MPI_Alltoall(ac,countStrips_,MPI_DOUBLE,bc,countStrips_,MPI_DOUBLE,commStrips_);
  stamps.push_back({"Redistribute slabs to strips",MPI_Wtime()});

  const int nphMe = nphMe_;
  const int nphTask = nphTask_;
  const int ns = ns_;
  const int nsStack = nsStack_;
  const int nStacks = nStacks_;
  const int nTasksStack = nTasksStack_;

  gpuFor(
    nphMe,nStacks,nTasksStack,nsTask,
    GPU_LAMBDA(const int ph, const int stack, const int idStack, const int sTask) {
      const int sStack = sTask+nsTask*idStack;
      const int s = sStack+nsStack*stack;
      if ((sStack < nsStack) && (s < ns)) {
        const int ia = s+ns*ph;
        const int ib = sTask+nsTask*(ph+nphTask*(idStack+nTasksStack*stack));
        ac[ia] = bc[ib];
      }
    });

  CHECK(cufftExecZ2Z(c2c_,ac,bc,CUFFT_FORWARD));
  CHECK(cudaMemcpy(ac,bc,bytes_,cudaMemcpyDeviceToDevice));
  CHECK(cufftExecZ2Z(c2c_,ac,bc,CUFFT_INVERSE));

  gpuFor(
    nStacks,nTasksStack,nphMe,nsTask,
    GPU_LAMBDA(const int stack, const int idStack, const int ph, const int sTask) {
      const int sStack = sTask+nsTask*idStack;
      const int s = sStack+nsStack*stack;
      if ((sStack < nsStack) && (s < ns)) {
        const int ia = sTask+nsTask*(ph+nphTask*(idStack+nTasksStack*stack));
        const int ib = s+ns*ph;
        ac[ia] = bc[ib];
      }
    });
  CHECK(cudaDeviceSynchronize());
  stamps.push_back({"1D complex-to-complex FFTs",MPI_Wtime()});

  MPI_Alltoall(ac,countStrips_,MPI_DOUBLE,bc,countStrips_,MPI_DOUBLE,commStrips_);
  stamps.push_back({"Redistribute strips to slabs",MPI_Wtime()});

  gpuFor(
    nsMe,np,nh,
    GPU_LAMBDA(const int s, const int p, const int h) {
      const int ia = h+nh*(p+np*s);
      const int ib = s+nsTask*(h+nh*p);
      ac[ia] = bc[ib];
    });

  CHECK(cufftExecZ2D(c2r2_,ac,b));

  const double divN = divN_;

  gpuFor(
    nTasksP,nTasksQ,nsMe,npTask,nqTask,
    GPU_LAMBDA(const int idp, const int idq, const int s, const int pDest, const int qDest) {
      const int p = pDest+npTask*idp;
      const int q = qDest+nqTask*idq;
      if ((p < np) && (q < nq)) {
        const int ia = qDest+nqTask*(pDest+npTask*(s+nsTask*(idq+nTasksQ*idp)));
        const int ib = q+nq*(p+np*s);
        a[ia] = divN*b[ib];
      }
    });

  CHECK(cudaDeviceSynchronize());
  stamps.push_back({"2D Complex-to-Real FFT",MPI_Wtime()});

  MPI_Alltoall(a,countStack_,MPI_DOUBLE,b,countStack_,MPI_DOUBLE,commStack_);
  stamps.push_back({"Redistribute slabs to 3D blocks",MPI_Wtime()});
}
 
#if 0
  const int nTasksP = nTasksP_;
  const int nTasksQ = nTasksQ_;
  const int np = np_;
  const int npTask = npTask_;
  const int nq = nq_;
  const int nqTask = nqTask_;
  const int nsMe = nsMe_;
  const int nsTask = nsTask_;

  gpuFor(
    nsMe,nTasksP,npTask,nTasksQ,nqTask,
    GPU_LAMBDA(const int s, const int idpSrc, const int pSrc, const int idqSrc, const int qSrc) {
      const int p = pSrc+npTask*idpSrc;
      const int q = qSrc+nqTask*idqSrc;
      if ((p < np) && (q < nq)) {
        const int ia = q+nq*(p+np*s);
        const int ib = qSrc+nqTask*(pSrc+npTask*(s+nsTask*(idqSrc+nTasksQ*idpSrc)));
        a[ia] = b[ib];
      }
    });

  CHECK(cufftExecD2Z(r2c2_,a,bc));

  const int nh = nh_;
  gpuFor(
    np,nh,nsMe,
    GPU_LAMBDA(const int p, const int h, const int s) {
      const int ia = s+nsTask*(h+nh*p);
      const int ib = h+nh*(p+np*s);
      ac[ia] = bc[ib];
    });

  CHECK(cudaDeviceSynchronize());
  stamps.push_back({"Real-to-complex 2D FFT",MPI_Wtime()});

  MPI_Alltoall(a,countStrips_,MPI_DOUBLE,b,countStrips_,MPI_DOUBLE,MPI_COMM_WORLD);
  stamps.push_back({"Redistribute 2D slabs to 1D pencils",MPI_Wtime()});

  const int nphMe = nphMe_;
  const int nphTask = nphTask_;
  const int ns = ns_;
  const int nStacks = nStacks_;
  const int nTasksStack = nTasksStack_;
  gpuFor(
    nphMe,nStacks,nTasksStack,nsTask,
    GPU_LAMBDA(const int ph, const int stack, const int task, const int sTask) {
      const int sStack = sTask+nsTask*task;
      if (sStack >= nsStack) return;
      const int s = sStack+nsStack*stack;
      if (s >= ns) return;
      const int ia = s+ns*ph;
      const int ib = sTask+nsTask*(ph+nphTask*(task+nTasksStack*stack));
      ac[ia] = bc[ib];
    });

  CHECK(cufftExecZ2Z(c2c_,ac,bc,CUFFT_FORWARD));

  const int phLo = phLo_;

  gpuFor(
    nphMe,ns,
    GPU_LAMBDA(const int ph0, const int s) {
      const int ph = phLo+ph0;
      const int p = ph/nh;
      const int h = ph%nh;
      const int iab = s+ns*ph0;
      if (p || h || s) {
        const double p2 = sqr(double(min(p,np-p))*ddp);
        const double s2 = sqr(double(min(s,ns-s))*dds);
        const double h2 = sqr(double(h)*ddh);
        const double d = -1.0/(p2+s2+h2);
        ac[iab] = cufftDoubleComplex{d*bc[iab].x,d*bc[iab].y};
      } else {
        ac[iab] = {0,0};
      }
    });
}
#endif

