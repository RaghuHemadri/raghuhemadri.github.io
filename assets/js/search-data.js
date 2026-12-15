// get the ninja-keys element
const ninja = document.querySelector('ninja-keys');

// add the home and posts menu items
ninja.data = [{
    id: "nav-home",
    title: "home",
    section: "Navigation",
    handler: () => {
      window.location.href = "/";
    },
  },{id: "nav-rl-amp-post-training",
          title: "rl &amp; post-training",
          description: "My work on reinforcement learning, LLM post-training and AI agents, with links to the papers, code and pull requests.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/rl-post-training/";
          },
        },{id: "nav-research",
          title: "research",
          description: "An overview of my research areas, from optimization and computer vision to LLMs for hardware design and reinforcement learning for AI agents.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/research/";
          },
        },{id: "nav-publications",
          title: "publications",
          description: "Papers, preprints and patent applications, newest first. My name is in italics. Author order is the order of the published version.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/publications/";
          },
        },{id: "nav-experience",
          title: "experience",
          description: "My jobs, internships, research appointments and education, newest first.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/experience/";
          },
        },{id: "nav-honors",
          title: "honors",
          description: "Academic honors, research recognition, selective programs, leadership and academic service, with links to the official records.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/honors/";
          },
        },{id: "nav-blog",
          title: "blog",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/blog/";
          },
        },{id: "nav-cv",
          title: "cv",
          description: "My full CV: experience, education, publications, honors and service, newest first.",
          section: "Navigation",
          handler: () => {
            window.location.href = "/cv/";
          },
        },{id: "post-archived-november-2025-actively-looking-for-full-time-ml-roles",
      
        title: "Archived (November 2025): Actively looking for full-time ML roles",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/neurips-hiring/";
        
      },
    },{id: "post-ml-sys-design-inside-apple-39-s-ai-generated-app-store-review-summaries",
      
        title: "ML Sys Design: Inside Apple&#39;s AI-Generated App Store Review Summaries",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/ml-sys-llm-summary/";
        
      },
    },{id: "post-ml-interview-fundamentals-and-implementation",
      
        title: "ML Interview: Fundamentals and Implementation",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/ml-interview/";
        
      },
    },{id: "post-dl-interview-fundamentals-and-implementation",
      
        title: "DL Interview: Fundamentals and Implementation",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/dl-interview/";
        
      },
    },{id: "post-ml-sys-design-how-hybrid-ai-delivers-speed-and-privacy",
      
        title: "ML Sys Design: How Hybrid AI Delivers Speed and Privacy",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/ml-sys-safari-ai/";
        
      },
    },{id: "post-ml-sys-design-building-the-ultimate-privacy-first-multi-modal-retrieval-engine",
      
        title: "ML Sys Design: Building the Ultimate Privacy-First, Multi-Modal Retrieval Engine",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/ml-sys-privacy-ret/";
        
      },
    },{id: "post-ml-sys-design-how-federated-learning-protects-your-privacy-while-improving-results",
      
        title: "ML Sys Design: How Federated Learning Protects Your Privacy While Improving Results",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/ml-sys-fed-learning/";
        
      },
    },{id: "post-ml-sys-design-how-ai-tags-new-apps-before-anyone-installs-them",
      
        title: "ML Sys Design:  How AI Tags New Apps Before Anyone Installs Them",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/ml-sys-ai-tags/";
        
      },
    },{id: "post-ml-sys-design-decoding-the-app-store-recommendation-system",
      
        title: "ML Sys Design: Decoding the App Store Recommendation System",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/app-store-reco/";
        
      },
    },{id: "post-ml-sys-design-youtube-recommendation-system",
      
        title: "ML Sys Design: YouTube Recommendation System",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/youtube-reco/";
        
      },
    },{id: "post-ml-sys-design-ml-design-interview",
      
        title: "ML Sys Design: ML Design Interview",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/ml-sys-design/";
        
      },
    },{id: "post-llm-interview-fundamentals-and-implementation",
      
        title: "LLM Interview: Fundamentals and Implementation",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/LLM-cheatsheet/";
        
      },
    },{id: "post-langgraph-cheatsheet-fundamentals-and-implementation",
      
        title: "LangGraph Cheatsheet: Fundamentals and Implementation",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/langgraph-cheatsheet/";
        
      },
    },{id: "post-genai-memory-in-ai-agents",
      
        title: "GenAI: Memory in AI Agents",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/genai-memory/";
        
      },
    },{id: "post-genai-model-context-protocol-mcp-from-fundamentals-to-real-world-applications",
      
        title: "GenAI: Model Context Protocol (MCP): From Fundamentals to Real‑World Applications",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/genai-mcp/";
        
      },
    },{id: "post-design-verification-introdution",
      
        title: "Design Verification — Introdution",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/aihd-design-verification/";
        
      },
    },{id: "post-genai-agentic-ai-101",
      
        title: "GenAI: Agentic AI 101",
      
      description: "",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/genai-101/";
        
      },
    },{id: "post-mlops-model-serving",
      
        title: "MLOps: Model serving",
      
      description: "From Concepts to Cutting-Edge Optimizations",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/mlops-model-serving/";
        
      },
    },{id: "post-mlops-model-training-infrastructure-and-platform",
      
        title: "MLOps: Model Training Infrastructure and Platform",
      
      description: "Infrastructure and platform requirements to support large model training.",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/mlops-model-training-and-infra/";
        
      },
    },{id: "post-mlops-model-training-at-scale",
      
        title: "MLOps: Model Training at Scale",
      
      description: "Techniques for training large-scale machine learning models.",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/mlops-large-model-training/";
        
      },
    },{id: "post-mlops-devops-for-ml-systems",
      
        title: "MLOps: DevOps for ML systems",
      
      description: "Overview of the blog series",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/mlops-devops/";
        
      },
    },{id: "post-mlops-cloud-computing-definitions",
      
        title: "MLOps: Cloud Computing Definitions",
      
      description: "Detailed explanations of concepts from `MLOps: Cloud Computing` blog",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/mlops-cloud-def/";
        
      },
    },{id: "post-mlops-cloud-computing",
      
        title: "MLOps: Cloud Computing",
      
      description: "Cloud Computing Basics for MLOps",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/mlops-cloud/";
        
      },
    },{id: "post-low-level-design-a-comprehensive-guide",
      
        title: "Low-Level Design: A Comprehensive Guide",
      
      description: "Explores fundamental principles, best practices, and patterns for crafting efficient, scalable, and maintainable system architectures.",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/lld/";
        
      },
    },{id: "post-mlops-introduction",
      
        title: "MLOps: Introduction",
      
      description: "Introduction to MLOps and discussion on why it is important.",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/mlops-intro/";
        
      },
    },{id: "post-mlops-overview",
      
        title: "MLOps: Overview",
      
      description: "Overview of the blog series",
      section: "Posts",
      handler: () => {
        
          window.location.href = "/blog/2025/mlops-overview/";
        
      },
    },{id: "news-joined-oracle-as-a-member-of-technical-staff",
          title: 'Joined Oracle as a Member of Technical Staff.',
          description: "",
          section: "News",},{id: "news-received-three-endowment-prizes-at-nit-warangal-the-salek-chand-memorial-scholarship-the-kalicharan-memorial-scholarship-and-the-chodavarapu-devalsharma-memorial-fund-prize-details",
          title: 'Received three endowment prizes at NIT Warangal: the Salek Chand Memorial Scholarship, the...',
          description: "",
          section: "News",},{id: "news-our-paper-on-low-rank-plus-sparse-matrix-decomposition-with-collaborators-at-iisc-was-published-online-in-ieee-tpami",
          title: 'Our paper on low-rank plus sparse matrix decomposition, with collaborators at IISc, was...',
          description: "",
          section: "News",},{id: "news-my-first-author-paper-censer-was-published-at-aaai-2022-in-the-special-track-on-ai-for-social-impact",
          title: 'My first-author paper CENSER was published at AAAI 2022, in the Special Track...',
          description: "",
          section: "News",},{id: "news-filed-a-u-s-patent-application-with-oracle-as-the-first-listed-inventor-it-was-published-in-september-2025",
          title: 'Filed a U.S. patent application with Oracle as the first-listed inventor. It was...',
          description: "",
          section: "News",},{id: "news-started-my-m-s-in-computer-engineering-at-nyu-tandon",
          title: 'Started my M.S. in Computer Engineering at NYU Tandon.',
          description: "",
          section: "News",},{id: "news-started-as-a-graduate-research-assistant-with-prof-siddharth-garg-at-nyu",
          title: 'Started as a graduate research assistant with Prof. Siddharth Garg at NYU.',
          description: "",
          section: "News",},{id: "news-received-the-david-chang-and-cecilia-m-chang-student-leadership-award-from-the-nyu-tandon-ece-department",
          title: 'Received the David Chang and Cecilia M. Chang Student Leadership Award from the...',
          description: "",
          section: "News",},{id: "news-joined-synopsys-as-a-machine-learning-research-intern",
          title: 'Joined Synopsys as a Machine Learning Research Intern.',
          description: "",
          section: "News",},{id: "news-my-first-author-paper-veriloc-was-accepted-at-neurips-2025",
          title: 'My first-author paper VeriLoC was accepted at NeurIPS 2025.',
          description: "",
          section: "News",},{id: "news-my-u-s-patent-application-with-oracle-was-published-as-us-2025-0291700-a1",
          title: 'My U.S. patent application with Oracle was published as US 2025/0291700 A1.',
          description: "",
          section: "News",},{id: "news-our-paper-veridispatcher-on-sending-rtl-generation-tasks-to-the-right-llms-is-on-arxiv",
          title: 'Our paper VeriDispatcher, on sending RTL generation tasks to the right LLMs, is...',
          description: "",
          section: "News",},{id: "news-joined-tesla-as-an-ai-intern-to-work-on-ai-for-chip-design",
          title: 'Joined Tesla as an AI Intern, to work on AI for chip design....',
          description: "",
          section: "News",},{id: "news-my-first-author-paper-r2v-agent-teaching-slms-when-to-ask-for-help-is-on-arxiv",
          title: 'My first-author paper R2V Agent: Teaching SLMs When to Ask for Help is...',
          description: "",
          section: "News",},{id: "news-graduated-from-nyu-tandon-with-an-m-s-in-computer-engineering-and-received-the-myron-m-rosenthal-award-for-best-ms-academic-achievement-in-electrical-and-computer-engineering",
          title: 'Graduated from NYU Tandon with an M.S. in Computer Engineering, and received the...',
          description: "",
          section: "News",},{id: "news-joined-microsoft-as-a-senior-software-engineer-ml-to-work-on-ai-for-ai-infrastructure",
          title: 'Joined Microsoft as a Senior Software Engineer – ML, to work on AI...',
          description: "",
          section: "News",},{id: "news-our-paper-trojanloc-an-llm-framework-that-finds-hardware-trojans-in-rtl-code-was-accepted-at-iccad-2026",
          title: 'Our paper TrojanLoC, an LLM framework that finds hardware Trojans in RTL code,...',
          description: "",
          section: "News",},{id: "news-opened-four-pull-requests-to-skyrl-an-open-source-rl-library-for-llms-one-adds-a-trajectory-level-gspo-objective-for-multi-turn-training",
          title: 'Opened four pull requests to SkyRL, an open-source RL library for LLMs. One...',
          description: "",
          section: "News",},{id: "projects-social-neuro-rl",
          title: 'Social Neuro RL',
          description: "Multi-agent Unity environments (a grid world and a food collector task) and a Q-learning baseline, to study coordination between agents.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/10_project/";
            },},{id: "projects-magnet-multi-agent-generative-network",
          title: 'MAGNET: Multi-Agent Generative Network',
          description: "An image generator in which two agents cooperate, inspired by multi-agent actor-critic learning. Trained to generate images like the CelebA dataset.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/11_project/";
            },},{id: "projects-meta-learning-with-exact-information-estimation",
          title: 'Meta-learning with exact information estimation',
          description: "Extends the paper &quot;Meta-Learning without Memorization&quot;. It estimates the mutual information in the meta-regularizer with MINE, for tasks that are not mutually exclusive.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/12_project/";
            },},{id: "projects-dr-dialog-healthcare-chatbot-with-mlops",
          title: 'Dr. Dialog: healthcare chatbot with MLOps',
          description: "A team project (4 contributors). An assistant built on TinyLlama-1.1B explains medical terms in health records. The project has distributed GPU training, continuous delivery with Argo CD, and monitoring with Grafana and Prometheus.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/13_project/";
            },},{id: "projects-parameter-efficient-resnet-with-channel-attention",
          title: 'Parameter-efficient ResNet with channel attention',
          description: "NYU Deep Learning course project. A ResNet with squeeze-and-excitation blocks reaches 96.04% test accuracy on CIFAR-10 with fewer than 5 million parameters.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/14_project/";
            },},{id: "projects-lora-fine-tuning-of-roberta-for-text-classification",
          title: 'LoRA fine-tuning of RoBERTa for text classification',
          description: "NYU Deep Learning course project. Low-Rank Adaptation (LoRA) on RoBERTa reaches 86.5% test accuracy on news classification with fewer than 1 million trainable parameters.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/15_project/";
            },},{id: "projects-adversarial-robustness-of-image-classifiers",
          title: 'Adversarial robustness of image classifiers',
          description: "NYU Deep Learning course project. Tests ResNet-34 and DenseNet-121 against FGSM, PGD and a patch-based PGD attack, and measures how well the attacks transfer between models.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/16_project/";
            },},{id: "projects-servicesaverai",
          title: 'ServiceSaverAI',
          description: "An AI agent that helps a user negotiate better prices for services such as moving, internet and insurance. It uses agent orchestration and the Model Context Protocol (MCP). Built in September 2025.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/18_project/";
            },},{id: "projects-r2v-agent",
          title: 'R2V Agent',
          description: "A small language model agent that learns from a teacher LLM with behavioral cloning and verifier-guided DPO, and asks the teacher for help only at risky steps. First-author arXiv preprint, 2026.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/19_project/";
            },},{id: "projects-age-and-gender-estimation",
          title: 'Age and gender estimation',
          description: "A CNN-based system that estimates the age and gender of each face in an image. Built with TensorFlow and dlib.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/1_project/";
            },},{id: "projects-skyrl-pull-requests",
          title: 'SkyRL pull requests',
          description: "Trajectory-level GSPO for multi-turn RL training, and three fixes for batching, padding and the inference prefix cache. Four open draft pull requests, 2026.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/20_project/";
            },},{id: "projects-grpo-for-ibm-granite",
          title: 'GRPO for IBM Granite',
          description: "GRPO training of IBM Granite 3.1 2B on GSM8K and RAGBench, with rule-based rewards for format and correctness. 2025.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/21_project/";
            },},{id: "projects-watchdog-rl-environment-for-ai-oversight",
          title: 'WatchDog: RL environment for AI oversight',
          description: "An OpenEnv environment that trains an agent to find errors, lies and misdirection in multi-agent conversations, with GRPO training of Qwen3-8B. Hackathon project, 2026.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/22_project/";
            },},{id: "projects-multi-agent-rl-in-particle-environments",
          title: 'Multi-agent RL in particle environments',
          description: "MAPPO-based multi-agent RL code with a context-conditioned reparameterization of the policy, written with MIT collaborators in 2022.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/23_project/";
            },},{id: "projects-groundhog-computer-use-agent-team",
          title: 'Groundhog: computer-use agent team',
          description: "A team of NVIDIA Nemotron agents that operates the Azure portal from screenshots, keeps a shared playbook and edits its own harness. Hackathon project, 2026.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/24_project/";
            },},{id: "projects-veriloc-code",
          title: 'VeriLoC code',
          description: "Code for VeriLoC (NeurIPS 2025): line-level prediction of timing and routing congestion from Verilog with LLM embeddings.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/25_project/";
            },},{id: "projects-gem-active",
          title: 'GEM-Active',
          description: "Adds activity-aware profiling and conservative event pruning to GEM, NVIDIA Research&#39;s GPU-accelerated RTL simulator.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/26_project/";
            },},{id: "projects-rally-master-ai",
          title: 'Rally Master AI',
          description: "Badminton video analysis. It uses pose estimation and a bird&#39;s-eye-view perspective transform to give feedback on player posture and movement.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/2_project/";
            },},{id: "projects-covivac-bot",
          title: 'Covivac Bot',
          description: "A Telegram bot that checked COVID-19 vaccine slot availability and sent alerts.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/3_project/";
            },},{id: "projects-log-file-summarization",
          title: 'Log File Summarization',
          description: "A tool that parses log files with the Drain algorithm and summarizes the main message patterns, to help with system monitoring and troubleshooting.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/4_project/";
            },},{id: "projects-3d-scene-reconstruction",
          title: '3D Scene Reconstruction',
          description: "Multi-view 3D reconstruction for the Image Matching Challenge 2023. It compares three feature matchers (LoFTR, DISK and KeyNetAffNetHardNet) with structure from motion.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/5_project/";
            },},{id: "projects-fitgen-personalized-exercise-planner",
          title: 'FitGen: personalized exercise planner',
          description: "Generates exercise plans from a user&#39;s fitness goals and personal data, with genetic algorithms and video pose analysis.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/6_project/";
            },},{id: "projects-reinforcement-learning-with-unity",
          title: 'Reinforcement learning with Unity',
          description: "Agents trained with Unity ML-Agents in simulated 3D environments.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/7_project/";
            },},{id: "projects-machine-learning-models-in-pytorch",
          title: 'Machine learning models in PyTorch',
          description: "My early PyTorch implementations of common machine learning models.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/8_project/";
            },},{id: "projects-stock-trading-with-rl",
          title: 'Stock trading with RL',
          description: "An experiment that trains RL agents on historical stock prices. It makes no claim about real trading returns.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/9_project/";
            },},{
        id: 'social-dblp',
        title: 'DBLP',
        section: 'Socials',
        handler: () => {
          window.open("https://dblp.org/pid/265/6463.html", "_blank");
        },
      },{
        id: 'social-email',
        title: 'email',
        section: 'Socials',
        handler: () => {
          window.open("mailto:%72%68%33%38%38%34@%6E%79%75.%65%64%75", "_blank");
        },
      },{
        id: 'social-github',
        title: 'GitHub',
        section: 'Socials',
        handler: () => {
          window.open("https://github.com/RaghuHemadri", "_blank");
        },
      },{
        id: 'social-linkedin',
        title: 'LinkedIn',
        section: 'Socials',
        handler: () => {
          window.open("https://www.linkedin.com/in/raghuhemadri", "_blank");
        },
      },{
        id: 'social-rss',
        title: 'RSS Feed',
        section: 'Socials',
        handler: () => {
          window.open("/feed.xml", "_blank");
        },
      },{
        id: 'social-scholar',
        title: 'Google Scholar',
        section: 'Socials',
        handler: () => {
          window.open("https://scholar.google.com/citations?user=eb3JyOoAAAAJ", "_blank");
        },
      },{
      id: 'light-theme',
      title: 'Change theme to light',
      description: 'Change the theme of the site to Light',
      section: 'Theme',
      handler: () => {
        setThemeSetting("light");
      },
    },
    {
      id: 'dark-theme',
      title: 'Change theme to dark',
      description: 'Change the theme of the site to Dark',
      section: 'Theme',
      handler: () => {
        setThemeSetting("dark");
      },
    },
    {
      id: 'system-theme',
      title: 'Use system default theme',
      description: 'Change the theme of the site to System Default',
      section: 'Theme',
      handler: () => {
        setThemeSetting("system");
      },
    },];
