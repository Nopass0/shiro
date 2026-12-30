package dev.shiro.motion;
import java.nio.*;
import java.util.*;
import static org.lwjgl.opengl.GL33.*;

/**
 * Synthetic EGL experiment only. Requires the dedicated context in PackedArea,
 * including an owned RGBA8 input, unit 0 and ordinary pack and render settings.
 * No desktop/window/default framebuffer or game access. Never ship this class.
 */
final class PackedSample implements AutoCloseable {
    static final int W=128,H=72;
    final int program,vao,texture,frame,sampler;
    final ByteBuffer buf=ByteBuffer.allocateDirect(W*H*3);
    final byte[] result=new byte[W*H*3];

    static String vs="""
        #version 330 core
        void main() {
            gl_Position=vec4(gl_VertexID==1?3.:-1., gl_VertexID==2?3.:-1.,0.,1.);
        }
        """;
    // Each byte computes ceil((a+b)/2) using OR minus half the XOR.
    // Round horizontally, vertically, then repeat for the next scale.
    static String fs(int n) {
        StringBuilder b=new StringBuilder("""
            #version 330 core
            uniform sampler2D image;
            layout(location=0) out vec4 value;
            uint blend(uint a, uint b) {
                return (a|b)-(((a^b)&0xfefefefeu)>>1u);
            }
            uint sampleAt(vec2 loc) {
                vec2 t=loc*vec2(1./(128.*N),1./(72.*N));
                uvec3 c=uvec3(textureLod(image,t,0.).rgb*255.+0.5); return c.r|(c.g<<8u)|(c.b<<16u);
            }
            void main(){
                vec2 base=vec2(gl_FragCoord.x-.5,72.-gl_FragCoord.y-.5) * N;
            """.replace("N",n+"."));
        for (int i=0;i<n;i++) {
            for(int j=0;j<n;j++) {
                int p=i*n+j;
                b.append("uint p"+p+" = sampleAt(base+vec2("+(j+.5)+","+(i+.5)+"));\n");
            }
            for(int s=1;s<n && (i+1)%(2*s)==0;s*=2)for(int j=0;j<n;j+=s*2) {
                int p=(i+1-2*s)*n+j, r=p+s*n;
                b.append("p"+p+"=blend(blend(p"+p+",p"+(p+s)+"),blend(p"+r+",p"+(r+s)+"));\n");
            }
        }
        return b.toString()+"value=vec4(vec3((uvec3(p0)>>uvec3(0,8,16))&255u)/255.,1.); }";
    }
    static int shader(int type,String source){
        int shader=glCreateShader(type);
        glShaderSource(shader,source);
        glCompileShader(shader);
        if(glGetShaderi(shader,GL_COMPILE_STATUS)==0)throw new AssertionError(glGetShaderInfoLog(shader));
        return shader;
    }
    PackedSample(int n){
        if (n!=1 && n!=2 && n!=4 && n!=8) throw new IllegalArgumentException();
        int vertex=shader(GL_VERTEX_SHADER,vs),fragment=shader(GL_FRAGMENT_SHADER,fs(n));
        program=glCreateProgram();
        glAttachShader(program,vertex);
        glAttachShader(program,fragment);
        glLinkProgram(program);
        if(glGetProgrami(program,GL_LINK_STATUS)==0)throw new AssertionError(glGetProgramInfoLog(program));
        glDeleteShader(vertex);glDeleteShader(fragment);
        vao=glGenVertexArrays();sampler=glGenSamplers();
        glSamplerParameteri(sampler,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
        glSamplerParameteri(sampler,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glSamplerParameteri(sampler,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glSamplerParameteri(sampler,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        frame=glGenFramebuffers();texture=glGenTextures();
        glBindTexture(GL_TEXTURE_2D,texture);
        glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,W,H,0,GL_RGBA,GL_UNSIGNED_BYTE,0L);
        glBindFramebuffer(GL_FRAMEBUFFER,frame);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture,0);
        if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
            throw new AssertionError("EGL target");
        glBindFramebuffer(GL_FRAMEBUFFER,0);
    }
    byte[] read(int color){
        glBindFramebuffer(GL_FRAMEBUFFER,frame);
        glViewport(0,0,W,H);
        glUseProgram(program);
        glBindVertexArray(vao);
        glBindTexture(GL_TEXTURE_2D,color);
        glBindSampler(0,sampler);
        glDrawArrays(GL_TRIANGLES,0,3);
        glReadPixels(0,0,W,H,GL_RGB,GL_UNSIGNED_BYTE,buf);
        glBindSampler(0,0);
        glBindVertexArray(0);
        glUseProgram(0);
        glBindFramebuffer(GL_FRAMEBUFFER,0);
        buf.get(0,result);
        return result;
    }
    void erase(){
        Arrays.fill(result,(byte)0);
        buf.put(0,result);
    }
    public void close(){
        erase();
        glDeleteFramebuffers(frame);
        glDeleteTextures(texture);
        glDeleteProgram(program);
        glDeleteVertexArrays(vao);
        glDeleteSamplers(sampler);
    }
}
