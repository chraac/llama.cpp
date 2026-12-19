// mme_epilogue_nop_gaudi2.c -- h1402 Item 2 test probe: the zero reference.
// The same launcher/TPC launch geometry as the widen/scale probe bodies with
// no memory traffic: measures the fixed per-launch cost (launch floor) so the
// epilogue's work can be separated from the launch itself.
#include "sync_gaudi2.h"

void main(tensor src, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    (void) src;
    (void) dst;
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word
}
