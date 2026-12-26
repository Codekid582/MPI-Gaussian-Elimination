\# MPI Gaussian Elimination



\## Overview



An academic parallel computing project that implements Gaussian elimination using the Message Passing Interface (MPI) in C++.



The project explores parallel computation, workload distribution, communication overhead, and execution performance.



\## Features



\- Random matrix generation with a fixed seed

\- Strictly diagonally dominant matrix generation

\- Cyclic row distribution across MPI processes

\- Parallel forward elimination

\- Sequential back substitution

\- Matrix and solution display

\- Multiple benchmark runs

\- Execution time measurement

\- Numerical solution verification



\## Technologies Used



\- C++

\- Microsoft MPI (MS-MPI)

\- Microsoft Visual Studio

\- Standard Template Library (STL)



\## Algorithm Workflow



1\. Rank 0 generates the augmented matrix.

2\. The matrix is broadcast to all processes.

3\. Rows are assigned using cyclic distribution.

4\. The pivot owner broadcasts the pivot row.

5\. Each process performs elimination on its assigned rows.

6\. Rank 0 performs back substitution.

7\. The solution is verified using the original matrix.



\## Requirements



\- Windows

\- Microsoft Visual Studio with C++ development tools

\- Microsoft MPI Runtime

\- Microsoft MPI SDK



\## How to Run



1\. Install the required development tools.

2\. Open the .vcxproj file in Visual Studio.

3\. Configure the MS-MPI include and library paths.

4\. Build the project in x64 Release mode.

5\. Open PowerShell in the executable directory.

6\. Run the program using mpiexec.



Example:



```powershell

mpiexec -n 4 ".\\MPI\_Gaussian Elimination.exe"

```



\## Performance Considerations



MPI does not always outperform sequential computation due to:



\- Communication overhead

\- Process synchronization

\- Replicated matrix storage

\- Sequential back substitution



The initial matrix broadcast is excluded from the measured execution time.



\## Known Limitations



\- Each process stores a complete matrix.

\- Fixed pivoting without partial pivoting.

\- Designed for generated diagonally dominant matrices.

\- Parallel speedup is not guaranteed.



\## My Contributions



\- MPI-based Gaussian elimination implementation

\- Cyclic row distribution

\- Pivot row broadcasting

\- Execution time measurement

\- Numerical solution verification



\## Development Approach



Developed as part of an academic group project for Parallel and Distributed Computing, with AI-assisted development and debugging.



This repository focuses on the MPI implementation.



\## Version



Version 1.0.0



