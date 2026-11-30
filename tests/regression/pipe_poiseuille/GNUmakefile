# GNUmakefile for the EB pipe_poiseuille regression test (tests/regression/pipe_poiseuille/).
# Needs embedded boundaries (USE_EB=TRUE); the local EBFunc.cpp shadows the
# default box in src/Geometry/EBFunc.cpp (VPATH, same mechanism as InitData.cpp).
#
# Usage:
#   make DIM=2                # test_pipe_poiseuille2d.gnu.ex
#   ./test_pipe_poiseuille2d.gnu.ex inputs
#   make DIM=3                # test_pipe_poiseuille3d.gnu.ex
#   ./test_pipe_poiseuille3d.gnu.ex inputs3d

TOP := ../../..

DIM ?= 2

USE_EB = TRUE

EBASE = test_pipe_poiseuille

CEXE_sources += test_pipe_poiseuille.cpp

include $(TOP)/Make.muphfasa
