#ifndef TH_GENERATOR
#define TH_GENERATOR

#include "THRandom.h"

/* A THGenerator contains all the state required for a single random number stream.
   Note that unlike PyTorch there is no mutex here. Errors are raised using longjmp()
   which does not run C++ destructors, so a lock_guard would leave the mutex locked.
   As in Torch7 a generator must not be used by several threads at the same time. */
struct THGenerator {
	THGeneratorState gen_state;
};

#endif
