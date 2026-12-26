// MPI_Gaussian Elimination.cpp : This file contains the 'main' function. Program execution begins and ends there.
//

#include <iostream>
#include <vector>
#include <random>
#include <mpi.h>
#include <iomanip>
#include <cmath>
#include <algorithm>

using namespace std;

int main(int argc, char* argv[]) {

    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int matrix_size = 0;
    char show_matrix = 'N';
    int test_runs = 1;

    if (rank == 0) {
        cout << "Enter matrix size : ";
        cin >> matrix_size;
    }
    MPI_Bcast(&matrix_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (matrix_size <= 0) {
        if (rank == 0) {
            cout << "Invalid matrix size." << endl;
        }

        MPI_Finalize();
        return 1;
    }

    mt19937 gen(42);
    uniform_real_distribution<double> dist(-1000.0, 1000.0);

    vector<vector<double>> matrix(matrix_size, vector<double>(matrix_size + 1));
    vector<vector<double>> original_matrix;

    if (rank == 0) {
        cout << "\nNumber of processes: " << size << endl;

        for (int i = 0; i < matrix_size; i++) {
            for (int j = 0; j < matrix_size + 1; j++) {
                matrix[i][j] = dist(gen);
            }
        }

        // Make the matrix strictly diagonally dominant
        for (int i = 0; i < matrix_size; i++) {
            double sum = 0;
            for (int j = 0; j < matrix_size; j++) {
                if (i != j) {
                    sum += abs(matrix[i][j]);
                }
            }
            matrix[i][i] = sum + 1;
        }

        original_matrix = matrix;

        while (true) {
            cout << "Show matrix? (Y/N) : ";
            cin >> show_matrix;
            if (show_matrix == 'y' || show_matrix == 'Y') {
                for (int i = 0; i < matrix_size; i++) {
                    for (int j = 0; j < matrix_size + 1; j++) {
                        cout << matrix[i][j] << "\t";
                    }
                    cout << endl;
                }
                break;
            }
            else if (show_matrix == 'n' || show_matrix == 'N') {
                break;
            }
            else {
                cout << "invalid input" << endl;
            }
        }

        while (true) {
            cout << "How many test need to run: ";
            cin >> test_runs;
            if (test_runs <= 0) {
                cout << "invalid input" << endl;
            }
            else
                break;
        }
    }

    MPI_Bcast(&test_runs, 1, MPI_INT, 0, MPI_COMM_WORLD);

    double execution_time = 0.0;
    double total_time = 0.0;
    double start_time = 0.0;
    double end_time = 0.0;
    vector<double> result(matrix_size);

    for (int run = 0; run < test_runs; run++) {

        if (rank == 0) {
            matrix = original_matrix;
        }
        //algorithm
        for (int i = 0; i < matrix_size; i++) {
            MPI_Bcast(matrix[i].data(), matrix_size + 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        start_time = MPI_Wtime();

        for (int step = 0; step < matrix_size; step++) {
            int pivot_owner = step % size;
            MPI_Bcast(matrix[step].data(), matrix_size + 1, MPI_DOUBLE, pivot_owner, MPI_COMM_WORLD);
            if (abs(matrix[step][step]) < 1e-10) {
                if (rank == 0) {
                    cout << "Zero or near-zero pivot detected." << endl;
                }

                MPI_Finalize();
                return 1;
            }
            for (int i = step + 1; i < matrix_size; i++) {
                if (i % size == rank) {
                    double factor = matrix[i][step] / matrix[step][step];
                    for (int j = step; j < matrix_size + 1; j++) {
                        matrix[i][j] -= factor * matrix[step][j];
                    }
                    matrix[i][step] = 0.0;
                }
            }
        }

        if (rank == 0) {
            // Back Substitution
            for (int i = matrix_size - 1; i >= 0; i--) {
                double sum = matrix[i][matrix_size];

                for (int j = i + 1; j < matrix_size; j++) {
                    sum -= matrix[i][j] * result[j];
                }

                result[i] = sum / matrix[i][i];
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);

        end_time = MPI_Wtime();

        if (rank == 0) {
            execution_time = end_time - start_time;
            total_time += execution_time;

            cout << "Run " << run + 1 << ": "
                << fixed << setprecision(8)
                << execution_time << " seconds" << endl;
        }
    }


    //show result
    if (rank == 0) {
        double average_time = total_time / test_runs;
        double max_error = 0.0;

        for (int i = 0; i < matrix_size; i++) {

            double sum = 0.0;

            for (int j = 0; j < matrix_size; j++) {
                sum += original_matrix[i][j] * result[j];
            }

            double error = abs(sum - original_matrix[i][matrix_size]);

            if (!isfinite(error)) {
                max_error = error;
                break;
            }

            if (error > max_error) {
                max_error = error;
            }
        }

        cout << "\nMaximum Error: " << scientific << max_error << defaultfloat << endl;

        if (isfinite(max_error) && max_error < 1e-6) {
            cout << "Solution Verification: PASSED" << endl;
        }
        else {
            cout << "Solution Verification: FAILED" << endl;
        }

        if (show_matrix == 'y' || show_matrix == 'Y') {

            cout << "\nResult Matrix :" << endl;

            for (int i = 0; i < matrix_size; i++) {
                for (int j = 0; j < matrix_size + 1; j++) {
                    cout << matrix[i][j] << "\t";
                }
                cout << endl;
            }
        }

        cout << "\nSolution :" << endl;

        for (int i = 0; i < matrix_size; i++) {
            cout << "X" << i + 1 << " = " << result[i] << endl;
        }
        cout << "\nExecution Time: " << fixed << setprecision(8) << execution_time << " seconds" << endl;

        if (test_runs != 1) {
            cout << "\nAverage Execution Time: " << fixed << setprecision(8) << average_time << " seconds" << endl;
            cout << "\nTotal Execution Time: " << fixed << setprecision(8) << total_time << " seconds" << endl;
        }
    }

    MPI_Finalize();
    return 0;
}

//cd "C:\Users\User\Downloads\MPI_Gaussian Elimination\x64\Release"
//mpiexec -n 4 ".\MPI_Gaussian Elimination.exe"

// Run program: Ctrl + F5 or Debug > Start Without Debugging menu
// Debug program: F5 or Debug > Start Debugging menu

// Tips for Getting Started: 
//   1. Use the Solution Explorer window to add/manage files
//   2. Use the Team Explorer window to connect to source control
//   3. Use the Output window to see build output and other messages
//   4. Use the Error List window to view errors
//   5. Go to Project > Add New Item to create new code files, or Project > Add Existing Item to add existing code files to the project
//   6. In the future, to open this project again, go to File > Open > Project and select the .sln file
// MPI_Gaussian Elimination.cpp : This file contains the 'main' function. Program execution begins and ends there.
//
