#pragma once

#include <mpi.h>

#include "gpu.hpp"
#include "TimeStamp.hpp"

/**
 * @brief Periodic Poisson solver using @ref Henry FFT filter.
 */
class ParisSlab {
  public:

    /**
     * @param[in] n[3] { Global number of cells in each dimension, without ghost cells. }
     * @param[in] lo[3] { Physical location of the global lower bound of each dimension. }
     * @param[in] hi[3] { Physical location of the global upper bound of each dimension, minus one grid cell.
     *                     The one-cell difference is because of the periodic domain.
     *                     See @ref Potential_Paris_3D::Initialize for an example computation of these arguments. }
     * @param[in] m[3] { Number of MPI tasks in each dimension. }
     * @param[in] id[3] { Coordinates of this MPI task, starting at `{0,0,0}`. }
     */
    ParisSlab(const int n[3], const double lo[3], const double hi[3], const int m[3], const int id[3]);

    ~ParisSlab();

    /**
     * @return { Number of bytes needed for array arguments for @ref solve. }
     */
    size_t bytes() const { return bytes_; }

    /**
     * @detail { Solves the Poisson equation for the potential derived from the provided density.
     *           Assumes periodic boundary conditions.
     *           Assumes fields have no ghost cells.
     *           Uses a 3D FFT provided by the @ref Henry class. }
     * @param[in] bytes { Number of bytes allocated for arguments @ref density and @ref potential.
     *                    Used to ensure that the arrays have enough extra work space. }
     * @param[in,out] density { Input density field. Modified as a work array.
     *                          Must be at least @ref bytes() bytes, likely larger than the original field. }
     * @param[out] potential { Output potential. Modified as a work array.
     *                         Must be at least @ref bytes() bytes, likely larger than the actual output field. }
     */
    void solve(size_t bytes, double *density, double *potential, std::vector<TimeStamp> &stamps) const;

  private:
    long bytes_;
    cufftHandle c2c_;
    cufftHandle c2r2_;
    MPI_Comm commStack_;
    MPI_Comm commStrips_;
    int countStack_;
    int countStrips_;
    double ddh_;
    double ddp_;
    double dds_;
    double divN_;
    int nh_;
    int np_;
    int nphMe_;
    int nphTask_;
    int npTask_;
    int nq_;
    int nqTask_;
    int ns_;
    int nsMe_;
    int nsStack_;
    int nStacks_;
    int nsTask_;
    int nTasksP_;
    int nTasksQ_;
    int nTasksStack_;
    int phLo_;
    cufftHandle r2c2_;
};
