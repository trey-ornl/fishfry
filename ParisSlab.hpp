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
    size_t bytes_; //!< Max local bytes needed for argument arrays
    cufftHandle c2c_; //!< Object for batched 1D complex foward and inverse FFTs
    cufftHandle c2r2_; //!< Object for batched 2D complex-to-real FFTs
    MPI_Comm commStack_; //!< Subcommunicator for plane of 3D blocks <-> stack of 2D slabs
    MPI_Comm commStrips_; //!< Reordered MPI_COMM_WORLD for slabs <-> columns
    int countStack_; //!< `count` argument for MPI_Alltoall over `commStack_`
    int countStrips_; //!< `count` arugment for MPI_Alltoall over `commStrips_`
    double ddh_; //!< Frequency-independent term for compressed dimension of Poisson solve
    double ddp_; //!< Frequency-independent term for middle dimension of Poisson solve
    double dds_; //!< Frequency-independent term for column dimension of Poisson solve
    double divN_; //!< Normalization factor for 3D FFTs
    int nh_; //!< Global number of complex points in fastest dimension
    int np_; //!< Global number of points in middle dimension
    int nphMe_; //!< Actual local number of columns in linearized 2D decomposition
    int nphTask_; //!< Max local number of columns in linearized 2D decomposition
    int npTask_; //!< Max local number of points in middle dimension
    int nq_; //!< Global number of points in slowest dimension
    int nqTask_; //!< Max local number of points in slowest dimension
    int ns_; //!< Global number of points in column dimension
    int nsMe_; //!< Actual local number of points in column dimension
    int nsStack_; //!< Max points in column dimension across slabs within `commStack_`
    int nStacks_; //!< Number of stacks of slabs in column dimension
    int nsTask_; //!< Max local number of points in column dimension
    int nTasksP_; //!< Number of MPI tasks in middle dimension
    int nTasksQ_; //!< Number of MPI tasks in slowest dimension
    int nTasksStack_; //!< Number of MPI tasks within a stack of slabs
    int phLo_; //!< Local starting linearized index for columns within 2D slab
    cufftHandle r2c2_; //!< Object for batched 2D real-to-complex FFTs
};
