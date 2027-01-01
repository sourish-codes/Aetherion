// Native CUDA C++ kernels. All shapes are bounds checked.
extern "C" __global__ void axpy(const float* x,const float* y,float* out,int n,float a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=a*x[i]+y[i];
}
extern "C" __global__ void reduce_atomic(const float* x,float* out,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)atomicAdd(out,x[i]);
}
extern "C" __global__ void reduce_block(const float* x,float* out,int n){
 extern __shared__ float s[];int t=threadIdx.x,i=blockIdx.x*blockDim.x+t;
 s[t]=i<n?x[i]:0.f;__syncthreads();
 for(int stride=blockDim.x/2;stride>0;stride>>=1){if(t<stride)s[t]+=s[t+stride];__syncthreads();}
 if(t==0)atomicAdd(out,s[0]);
}
extern "C" __global__ void transpose_naive(const float* x,float* out,int rows,int cols){
 int c=blockIdx.x*blockDim.x+threadIdx.x,r=blockIdx.y*blockDim.y+threadIdx.y;
 if(r<rows&&c<cols)out[c*rows+r]=x[r*cols+c];
}
extern "C" __global__ void transpose_tiled(const float* x,float* out,int rows,int cols){
 __shared__ float tile[16][17];
 int c=blockIdx.x*16+threadIdx.x,r=blockIdx.y*16+threadIdx.y;
 if(r<rows&&c<cols)tile[threadIdx.y][threadIdx.x]=x[r*cols+c];
 __syncthreads();
 int oc=blockIdx.y*16+threadIdx.x,orr=blockIdx.x*16+threadIdx.y;
 if(orr<cols&&oc<rows)out[orr*rows+oc]=tile[threadIdx.x][threadIdx.y];
}
extern "C" __global__ void gemm_naive(const float* a,const float* b,float* c,int m,int n,int k){
 int col=blockIdx.x*16+threadIdx.x,row=blockIdx.y*16+threadIdx.y;
 if(row<m&&col<n){float sum=0;for(int i=0;i<k;i++)sum+=a[row*k+i]*b[i*n+col];c[row*n+col]=sum;}
}
extern "C" __global__ void gemm_tiled(const float* a,const float* b,float* c,int m,int n,int k){
 __shared__ float A[16][16],B[16][16];int tx=threadIdx.x,ty=threadIdx.y;
 int col=blockIdx.x*16+tx,row=blockIdx.y*16+ty;float sum=0;
 for(int j=0;j<k;j+=16){
 A[ty][tx]=(row<m&&j+tx<k)?a[row*k+j+tx]:0.f;
 B[ty][tx]=(j+ty<k&&col<n)?b[(j+ty)*n+col]:0.f;
 __syncthreads();for(int l=0;l<16;l++)sum+=A[ty][l]*B[l][tx];__syncthreads();
 }if(row<m&&col<n)c[row*n+col]=sum;
}
extern "C" __global__ void softmax_serial(const float* x,float* out,int rows,int cols){
 int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=rows)return;
 float mx=-3.402823466e38f;for(int c=0;c<cols;c++)mx=fmaxf(mx,x[r*cols+c]);
 float sum=0;for(int c=0;c<cols;c++)sum+=expf(x[r*cols+c]-mx);
 for(int c=0;c<cols;c++)out[r*cols+c]=expf(x[r*cols+c]-mx)/sum;
}
extern "C" __global__ void softmax_parallel(const float* x,float* out,int rows,int cols){
 extern __shared__ float s[];int r=blockIdx.x,t=threadIdx.x;
 float mx=-3.402823466e38f;for(int c=t;c<cols;c+=blockDim.x)mx=fmaxf(mx,x[r*cols+c]);s[t]=mx;__syncthreads();
 for(int d=blockDim.x/2;d>0;d>>=1){if(t<d)s[t]=fmaxf(s[t],s[t+d]);__syncthreads();}
 mx=s[0];__syncthreads();float sum=0;
 for(int c=t;c<cols;c+=blockDim.x)sum+=expf(x[r*cols+c]-mx);
 s[t]=sum;__syncthreads();for(int d=blockDim.x/2;d>0;d>>=1){if(t<d)s[t]+=s[t+d];__syncthreads();}
 sum=s[0];for(int c=t;c<cols;c+=blockDim.x)out[r*cols+c]=expf(x[r*cols+c]-mx)/sum;
}
extern "C" __global__ void histogram_atomic(const int* x,int* out,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)atomicAdd(out+x[i],1);
}
extern "C" __global__ void histogram_shared(const int* x,int* out,int n){
 __shared__ int bins[256];int t=threadIdx.x;bins[t]=0;__syncthreads();
 int i=blockIdx.x*blockDim.x+t;if(i<n)atomicAdd(bins+x[i],1);__syncthreads();
 if(bins[t])atomicAdd(out+t,bins[t]);
}

// V1.0 fusion experiments.
extern "C" __global__ void relu(const float* x,float* out,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=fmaxf(0.f,x[i]);
}
extern "C" __global__ void axpy_relu(const float* x,const float* y,float* out,int n,float a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=fmaxf(0.f,a*x[i]+y[i]);
}
