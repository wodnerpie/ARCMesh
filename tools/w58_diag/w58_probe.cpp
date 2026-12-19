// W58 diagnostic probe (evaluation only). Minimises two W57 failures:
//  (A) warm-process forced-extract +4MiB succeeds instead of refusing
//  (B) cold orient +256KiB faults 0xC00000FD (stack overflow) instead of bad_alloc
// Modes (argv[1]):
//  heap-warm | heap-cold : extract cap test with/without prior warm allocations
//  heap-baseline         : private before/after _heapmin + reuse alloc under cap
//  orient-noshield       : extract unbounded, orient capped, C++ catch only
//  orient-shield         : same inside SEH shield capturing ExceptionInformation
//  orient-precommit      : touch deep stack before cap, then orient-shield logic
//  fault-inject          : deliberate null deref under a generous cap inside shield
#include "w57_bounded.hpp"
#include "geometry/analytic_field.h"
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static std::uint64_t priv() { return w57::snapshotMemory().privateBytes; }
static std::uint64_t peakp() { return w57::snapshotMemory().peakPrivateBytes; }

static arcmesh::FusionResult smallField()
{
    arcmesh::SampleOptions so; so.voxelSize = 0.05;
    return arcmesh::sampleField(arcmesh::sphereField({0.11,-0.07,0.03},0.62),
        arcmesh::centeredWindow({0.11,-0.07,0.03},48,0.05), so);
}
static arcmesh::FusionResult s2likeField()
{
    // Match w57_runner synthetic s2 exactly (centre/radius/voxel/n, weight x2)
    const arcmesh::Vec3 c{-0.31,0.17,0.12};
    arcmesh::SampleOptions so; so.voxelSize = 0.045;
    auto f = arcmesh::sampleField(arcmesh::sphereField(c,0.66), arcmesh::centeredWindow(c,60,0.045), so);
    for (auto& b: f.blocks) for (auto& v: b.voxels) if (v.weight>0) v.weight*=2.0f;
    return f;
}
static w56::Options enabledOpts()
{
    w56::Options o; o.extract.conflictLocalTriangulation=true; o.orientEnabled=true;
    o.orientExtraBytesBudget = 1ull<<30; return o;
}

// recursive stack toucher: commit ~depthKB of stack with volatile touches
volatile char* g_sink=nullptr;
__declspec(noinline) int touchStack(int frames, int frameBytes, volatile char* sink)
{
    char buf[4096];
    std::memset(buf, 1, sizeof(buf));
    volatile char s = buf[frameBytes % 4096];
    g_sink = buf; // prevent opt away (buf address escapes)
    if (frames<=1) { volatile char t=s; return t; }
    return touchStack(frames-1, frameBytes, sink) + s + buf[0];
}

int heapBaseline(w57::JobCap& job, bool /*warm*/)
{
    std::cout << "[BASE] start priv="<<priv()<<" peak="<<peakp()<<"\n";
    {
        std::vector<char> churn(16ull<<20, 7);
        volatile char sink = churn[churn.size()/2]; (void)sink;
        std::cout << "[BASE] after 16MiB touch priv="<<priv()<<" peak="<<peakp()<<"\n";
    }
    std::cout << "[BASE] after free priv="<<priv()<<" peak="<<peakp()<<"\n";
    int hm = _heapmin();
    std::cout << "[BASE] _heapmin ret="<<hm<<" priv="<<priv()<<" peak="<<peakp()<<"\n";
    std::string err;
    std::uint64_t base = priv();
    if (!job.setLimit(base + (4ull<<20), err)) { std::cout<<"setLimit fail "<<err<<"\n"; return 2; }
    std::cout << "[BASE] limit=base+4MiB base="<<base<<" limit="<<job.limit()<<"\n";
    bool ok8=false, ok3=false;
    try { std::vector<char> a(8ull<<20, 3); volatile char s=a[a.size()/2]; (void)s; ok8=true;
          std::cout<<"[BASE] 8MiB touched alloc under +4MiB cap: OK priv="<<priv()<<"\n"; }
    catch(const std::exception& e){ std::cout<<"[BASE] 8MiB alloc under +4MiB cap: EXC "<<e.what()<<" priv="<<priv()<<"\n"; }
    try { std::vector<char> a(3ull<<20, 3); volatile char s=a[a.size()/2]; (void)s; ok3=true;
          std::cout<<"[BASE] 3MiB touched alloc under +4MiB cap: OK priv="<<priv()<<"\n"; }
    catch(const std::exception& e){ std::cout<<"[BASE] 3MiB alloc under +4MiB cap: EXC "<<e.what()<<" priv="<<priv()<<"\n"; }
    // many small allocations (heap free list reuse pattern like vectors of verts/faces)
    bool okMany=false;
    try {
        std::vector<std::vector<char>> many;
        for(int i=0;i<2000;i++){ many.emplace_back(4096, (char)i); }
        volatile char s=many[100][10]; (void)s; okMany=true;
        std::cout<<"[BASE] 2000x4KiB allocs under cap: OK priv="<<priv()<<"\n";
    } catch(const std::exception& e){ std::cout<<"[BASE] many allocs EXC "<<e.what()<<" priv="<<priv()<<"\n"; }
    job.setLimit(w57::kGenerousLimitBytes, err);
    std::cout<<"[BASE] ok8="<<ok8<<" ok3="<<ok3<<" okMany="<<okMany<<"\n";
    return 0;
}

int heapExtract(w57::JobCap& job, const arcmesh::FusionResult& field, bool warmBeforeField)
{
    if (warmBeforeField) {
        // replicate w57_tests order: failed 512MiB, 16MiB churn, unbounded combine
        std::string err; job.setLimit(job.currentPrivateBytes()+(2ull<<20), err);
        try { std::vector<char> huge(512ull<<20,0); (void)huge[0]; } catch(...){}
        job.setLimit(w57::kGenerousLimitBytes, err);
        { std::vector<char> c(16ull<<20,7); volatile char s=c[c.size()/2]; (void)s; }
        w57::Telemetry t; w57::Hooks h; auto cap0=[](w57::Stage){return false;};
        auto br = w57::combineBounded(field, enabledOpts(), nullptr, nullptr, t, h, cap0);
        std::cout<<"[HEAP] warm unbounded combine ok="<<br.ok<<" code="<<br.code<<" V="<<br.mesh.vertices.size()<<" F="<<br.mesh.triangles.size()<<" priv="<<priv()<<" peak="<<peakp()<<"\n";
    }
    // now capped extract, instrumented hook
    std::uint64_t baseBefore=priv();
    w57::Telemetry telem; w57::Hooks hooks; std::string hookErr;
    std::uint64_t hookBase=0, hookAfterShrink=0; int heapminRet=999;
    hooks.beforeStage = [&](w57::Stage s){
        if (s==w57::Stage::Extract) {
            std::cout<<"[HEAP] hook Extract pre-shrink priv="<<priv()<<" peak="<<peakp()<<"\n";
            hookBase = priv();
            heapminRet = _heapmin();
            hookAfterShrink = priv();
            std::uint64_t lim = hookAfterShrink + (4ull<<20);
            std::cout<<"[HEAP] hook _heapmin ret="<<heapminRet<<" afterShrink priv="<<hookAfterShrink<<" limit="<<lim<<"\n";
            if(!job.setLimit(lim, hookErr)) std::cout<<"hookErr "<<hookErr<<"\n";
        } else if (s==w57::Stage::Orient) {
            std::cout<<"[HEAP] hook Orient entry priv="<<priv()<<" peak="<<peakp()<<" peakDeltaSinceExtractHook="<<((long long)peakp()-(long long)hookAfterShrink)<<"\n";
            std::string e2; job.setLimit(w57::kGenerousLimitBytes, e2);
        }
    };
    auto cappedFn = [](w57::Stage s){ return s==w57::Stage::Extract||s==w57::Stage::Validate; };
    w57::MemorySampler samplerObj; samplerObj.start();
    auto br = w57::combineBounded(field, enabledOpts(), &job, &samplerObj, telem, hooks, cappedFn);
    samplerObj.stop();
    std::cout<<"[HEAP] sampler stagePeakExtract(current)="<<samplerObj.stagePeakPrivate(w57::Stage::Extract)
             <<" stagePeakValidate(current)="<<samplerObj.stagePeakPrivate(w57::Stage::Validate)
             <<" samples="<<samplerObj.samples()<<"\n";
    std::string err; job.setLimit(w57::kGenerousLimitBytes, err);
    std::cout<<"[HEAP] result ok="<<br.ok<<" code="<<br.code<<" stage="<<br.failedStage
             <<" V="<<br.mesh.vertices.size()<<" F="<<br.mesh.triangles.size()
             <<" baseBefore="<<baseBefore<<" hookBase="<<hookBase<<" afterShrink="<<hookAfterShrink
             <<" peakDuring="<<peakp()<<" privAfter="<<priv()
             <<" telemLimitExtract="<<telem.limitInStage[(size_t)w57::Stage::Extract]
             <<" telemPrivStartExtract="<<telem.privateAtStageStart[(size_t)w57::Stage::Extract]<<"\n";
    // unbounded reference demand: extractSurface alone in this same warmed process now
    {
        auto snap0=priv(); auto pk0=peakp();
        auto m = arcmesh::extractSurface(field, enabledOpts().extract);
        std::cout<<"[HEAP] post-hoc unbounded extractSurface V="<<m.vertices.size()<<" F="<<m.triangles.size()
                 <<" privDelta="<<( (long long)priv()-(long long)snap0)<<" priv="<<priv()<<" peakDelta="<<((long long)peakp()-(long long)pk0)<<"\n";
    }
    return br.ok?0:10;
}

// ---- SEH shield capturing exception info ----
struct Shield { const arcmesh::FusionResult* field; const w56::Options* options;
    w57::JobCap* job; w57::MemorySampler* sampler=nullptr; w57::Telemetry* telem; const w57::Hooks* hooks;
    const std::function<bool(w57::Stage)>* capped; w57::BoundedResult* out;
    int status=0; unsigned long code=0; unsigned long long faultAddr=0; unsigned long long faultInfo0=0;
    unsigned long long rspAtFault=0; char what[128]={}; };
__declspec(noinline) void shieldBody(Shield* a){
    try { *a->out = w57::combineBounded(*a->field,*a->options,a->job,a->sampler,*a->telem,*a->hooks,*a->capped); a->status=0; }
    catch(const std::bad_alloc& e){ a->status=1; std::snprintf(a->what,sizeof(a->what),"%s",e.what()); }
    catch(const std::exception& e){ a->status=2; std::snprintf(a->what,sizeof(a->what),"%s",e.what()); }
    catch(...){ a->status=3; }
}
__declspec(noinline) long shieldFilter(const EXCEPTION_POINTERS* ep, Shield* a){
    a->status=4;
    if(ep && ep->ExceptionRecord){
        a->code = ep->ExceptionRecord->ExceptionCode;
        a->faultInfo0 = ep->ExceptionRecord->NumberParameters>0 ? (unsigned long long)ep->ExceptionRecord->ExceptionInformation[0]:0;
        a->faultAddr = ep->ExceptionRecord->NumberParameters>1 ? (unsigned long long)ep->ExceptionRecord->ExceptionInformation[1]:0;
    }
    if(ep && ep->ContextRecord){
#ifdef _M_X64
        a->rspAtFault = ep->ContextRecord->Rsp;
#endif
    }
    return EXCEPTION_EXECUTE_HANDLER;
}
__declspec(noinline) void shieldRun(Shield* a){
    __try { shieldBody(a); }
    __except(shieldFilter(GetExceptionInformation(), a)){
        a->status=4;
    }
}

int orientMode(w57::JobCap& job, const arcmesh::FusionResult& field, int mode)
{
    // mode: 0 noshield, 1 shield, 2 shield+precommit stack, 3 shield+sampler, 4 noshield+sampler
    w57::MemorySampler samplerObj;
    w57::MemorySampler* samplerPtr = nullptr;
    if (mode>=3) { samplerObj.start(); samplerPtr=&samplerObj; std::cout<<"[ORIENT] sampler started priv="<<priv()<<"\n"; }
    if (mode==2) {
        // commit extra stack before any cap: ~64 frames x ~4KiB buf = 256KiB (default reserve 1MiB; many paths already <128KiB)
        volatile int r = touchStack(48, 2048, nullptr);
        std::cout<<"[ORIENT] precommit touchStack ret="<<r<<" priv="<<priv()<<"\n";
        // also probe current thread stack bounds via TEB
#ifdef _M_X64
        // NtCurrentTeb via gs:[0x30] inline not portable in C++ here; skip
#endif
    }
    w57::Telemetry telem; w57::Hooks hooks; std::string hookErr;
    std::uint64_t orientBase=0;
    hooks.beforeStage = [&](w57::Stage s){
        if (s==w57::Stage::Orient) {
            int hm=_heapmin();
            orientBase = priv();
            std::string e2;
            std::uint64_t lim = orientBase + (256ull<<10);
            std::cout<<"[ORIENT] hook orient _heapmin="<<hm<<" base="<<orientBase<<" limit="<<lim<<" peak="<<peakp()<<"\n";
            if(!job.setLimit(lim,e2)) std::cout<<"hookErr "<<e2<<"\n";
        }
    };
    std::function<bool(w57::Stage)> cappedFn = [](w57::Stage s){ return s==w57::Stage::Orient||s==w57::Stage::Serialize; };
    w57::BoundedResult br;
    std::string err;
    if (mode==0 || mode==4) {
        try { br = w57::combineBounded(field, enabledOpts(), &job, samplerPtr, telem, hooks, cappedFn);
              std::cout<<"[ORIENT-noshield] returned ok="<<br.ok<<" code="<<br.code<<" stage="<<br.failedStage<<" V="<<br.mesh.vertices.size()<<" F="<<br.mesh.triangles.size()<<" priv="<<priv()<<" peak="<<peakp()<<"\n"; }
        catch(const std::bad_alloc& e){ std::cout<<"[ORIENT-noshield] ESCAPED bad_alloc "<<e.what()<<" priv="<<priv()<<"\n"; }
        catch(const std::exception& e){ std::cout<<"[ORIENT-noshield] ESCAPED exception "<<e.what()<<"\n"; }
        catch(...){ std::cout<<"[ORIENT-noshield] ESCAPED unknown\n"; }
    } else {
        Shield sh; sh.field=&field; sh.options=nullptr; // set below via local opts lifetime
        w56::Options opts = enabledOpts();
        sh.options=&opts; sh.job=&job; sh.sampler=samplerPtr; sh.telem=&telem; sh.hooks=&hooks; sh.capped=&cappedFn; sh.out=&br;
        shieldRun(&sh);
        std::cout<<"[ORIENT-shield] status="<<sh.status<<" sehCode="<<sh.code<<" faultInfo0="<<sh.faultInfo0
                 <<" faultAddr=0x"<<std::hex<<sh.faultAddr<<std::dec<<" rspAtFault=0x"<<std::hex<<sh.rspAtFault<<std::dec
                 <<" what="<<sh.what<<" brOk="<<br.ok<<" brCode="<<br.code<<" brStage="<<br.failedStage
                 <<" orientBase="<<orientBase<<" priv="<<priv()<<" peak="<<peakp()<<"\n";
        // stack bounds: VirtualQuery around rsp
        MEMORY_BASIC_INFORMATION mbi{};
        if (::VirtualQuery((void*)(uintptr_t)sh.rspAtFault, &mbi, sizeof(mbi))) {
            std::cout<<"[ORIENT-shield] VirtualQuery(rsp) base=0x"<<std::hex<<(uintptr_t)mbi.BaseAddress
                     <<" allocBase=0x"<<(uintptr_t)mbi.AllocationBase<<" region="<<mbi.RegionSize
                     <<" state="<<mbi.State<<" protect=0x"<<mbi.Protect<<std::dec<<"\n";
        }
        if (::VirtualQuery((void*)(uintptr_t)sh.faultAddr, &mbi, sizeof(mbi))) {
            std::cout<<"[ORIENT-shield] VirtualQuery(fault) base=0x"<<std::hex<<(uintptr_t)mbi.BaseAddress
                     <<" allocBase=0x"<<(uintptr_t)mbi.AllocationBase<<" region="<<mbi.RegionSize
                     <<" state="<<mbi.State<<" protect=0x"<<mbi.Protect<<std::dec<<"\n";
        }
    }
    job.setLimit(w57::kGenerousLimitBytes, err);
    if (samplerPtr) { samplerObj.stop(); std::cout<<"[ORIENT] sampler samples="<<samplerObj.samples()<<" peakPriv="<<samplerObj.peakPrivate()<<" stagePeakOrient="<<samplerObj.stagePeakPrivate(w57::Stage::Orient)<<" stagePeakValidate="<<samplerObj.stagePeakPrivate(w57::Stage::Validate)<<"\n"; }
    std::cout<<"[ORIENT] after raise priv="<<priv()<<" peak="<<peakp()<<" telemStagesStart="<<telem.privateAtStageStart[3]<<"\n";
    return 0;
}

__declspec(noinline) void faultBody(Shield* a){ (void)a; volatile char* p=nullptr; *p=1; }
__declspec(noinline) void faultRun(Shield* a){
    __try { faultBody(a); }
    __except(shieldFilter(GetExceptionInformation(), a)){ a->status=4; }
}

int main(int argc,char**argv){
    if(argc<2){ std::cerr<<"usage w58_probe <mode>\n"; return 2; }
    std::string mode=argv[1];
    std::string err; w57::JobCap job;
    bool jok = job.init(err);
    std::cout<<"[MAIN] mode="<<mode<<" jobOk="<<jok<<" err="<<err<<" priv="<<priv()<<"\n";
    if(!jok) return 3;
    job.setLimit(w57::kGenerousLimitBytes, err);
    if(mode=="heap-baseline"){ int r=heapBaseline(job,false); std::cout<<"[MAIN] done\n"; return r; }
    if(mode=="heap-cold"){ auto f=smallField(); std::cout<<"[HEAP] cold field blocks="<<f.blocks.size()<<" priv="<<priv()<<"\n"; return heapExtract(job,f,false); }
    if(mode=="heap-warm"){ auto f=smallField(); std::cout<<"[HEAP] warm field blocks="<<f.blocks.size()<<" priv="<<priv()<<"\n"; return heapExtract(job,f,true); }
    if(mode=="heap-warm-nofieldwarm"){
        // field created AFTER warm combine of a dummy field? replicate test order exactly is heap-warm (field exists during warm combine)
        auto f=smallField(); return heapExtract(job,f,true);
    }
    if(mode=="orient-noshield"){ auto f=s2likeField(); std::cout<<"[ORIENT] field blocks="<<f.blocks.size()<<" priv="<<priv()<<"\n"; return orientMode(job,f,0); }
    if(mode=="orient-shield"){ auto f=s2likeField(); std::cout<<"[ORIENT] field blocks="<<f.blocks.size()<<" priv="<<priv()<<"\n"; return orientMode(job,f,1); }
    if(mode=="orient-precommit"){ auto f=s2likeField(); return orientMode(job,f,2); }
    if(mode=="orient-sampler-shield"){ auto f=s2likeField(); return orientMode(job,f,3); }
    if(mode=="orient-sampler-noshield"){ auto f=s2likeField(); return orientMode(job,f,4); }
    if(mode=="fault-inject"){ Shield sh; faultRun(&sh);
        std::cout<<"[FAULT] status="<<sh.status<<" code="<<sh.code<<" faultAddr=0x"<<std::hex<<sh.faultAddr<<std::dec<<"\n"; return 0; }
    std::cerr<<"unknown mode\n"; return 2;
}
